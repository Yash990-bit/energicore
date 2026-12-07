"""HTTP REST telemetry adapter with timeouts, bounded retries, and provenance."""

from __future__ import annotations

import hashlib
import ipaddress
import socket
import time
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from energicore.telemetry.adapters.base import (
    TelemetryMappingConfig,
    TelemetrySourceAdapter,
    TelemetrySourceUnavailableError,
    apply_telemetry_mapping,
)
from energicore.telemetry.schemas import (
    TELEMETRY_SCHEMA_VERSION,
    TelemetryIngestionReport,
    TelemetryQualityReport,
)
from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps
from energicore.telemetry.validators import validate_telemetry_dataframe


def _is_disallowed_ip(ip_str: str, allow_private_network: bool) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    if ip.is_private and not allow_private_network:
        return True
    return False


class _PinnedTLSAdapter(HTTPAdapter):
    """Requests HTTPAdapter pinning TLS SNI and certificate hostname verification to the original host."""

    def __init__(self, server_hostname: str, **kwargs: Any) -> None:
        self._server_hostname = server_hostname
        super().__init__(**kwargs)

    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> Any:
        pool_kwargs["assert_hostname"] = self._server_hostname
        pool_kwargs["server_hostname"] = self._server_hostname
        return super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)


def resolve_and_pin_telemetry_endpoint(
    endpoint_url: str,
    allow_http: bool = False,
    allow_private_network: bool = False,
    resolve_dns: bool = True,
    dns_resolver: Callable[[str, int], list[str]] | None = None,
) -> tuple[str, str | None, str]:
    """Validate URL scheme/IPs and return (cleaned_url, pinned_ip, original_host_header)."""
    cleaned = endpoint_url.strip()
    if not cleaned:
        raise ValueError("endpoint_url must be non-empty.")
    parsed = urlparse(cleaned)
    allowed_schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValueError(
            f"Unsupported telemetry URL scheme {parsed.scheme!r}; allowed={sorted(allowed_schemes)}."
        )
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("endpoint_url must include a valid hostname.")
    if hostname.lower() == "localhost":
        raise ValueError("Telemetry endpoint hostname 'localhost' is blocked.")

    host_header = hostname if parsed.port is None else f"{hostname}:{parsed.port}"

    # Check literal IP hostnames immediately
    try:
        ip_obj = ipaddress.ip_address(hostname)
        if _is_disallowed_ip(hostname, allow_private_network=allow_private_network):
            raise ValueError(f"Telemetry endpoint IP {hostname!r} is blocked by SSRF policy.")
        return cleaned, str(ip_obj), host_header
    except ValueError as exc:
        if "blocked" in str(exc):
            raise

    pinned_ip: str | None = None
    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        if dns_resolver is not None:
            ips = dns_resolver(hostname, port)
        else:
            try:
                infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
            except socket.gaierror as exc:
                raise TelemetrySourceUnavailableError(f"Failed to resolve telemetry host {hostname!r}.") from exc
            ips = [str(info[4][0]) for info in infos if info[4]]
        if not ips:
            raise TelemetrySourceUnavailableError(f"No IP addresses resolved for telemetry host {hostname!r}.")
        for ip_str in ips:
            if _is_disallowed_ip(ip_str, allow_private_network=allow_private_network):
                raise ValueError(f"Telemetry endpoint resolved to blocked IP {ip_str!r}.")
        pinned_ip = ips[0]

    return cleaned, pinned_ip, host_header


def validate_telemetry_endpoint_url(
    endpoint_url: str,
    allow_http: bool = False,
    allow_private_network: bool = False,
    resolve_dns: bool = True,
    dns_resolver: Callable[[str, int], list[str]] | None = None,
) -> str:
    """Validate telemetry endpoint scheme and block loopback/link-local/metadata/private IPs unless explicitly allowed."""
    cleaned, _, _ = resolve_and_pin_telemetry_endpoint(
        endpoint_url,
        allow_http=allow_http,
        allow_private_network=allow_private_network,
        resolve_dns=resolve_dns,
        dns_resolver=dns_resolver,
    )
    return cleaned


class HTTPTelemetryAdapter(TelemetrySourceAdapter):
    """Ingests facility telemetry from an HTTP JSON API with bounded retries, session cleanup, and SSRF guards."""

    def __init__(
        self,
        endpoint_url: str,
        source_id: str = "http_facility_api",
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        auth_token: str | None = None,
        auth_header: str = "Authorization",
        auth_scheme: str = "Bearer",
        records_key: str | None = "records",
        max_records: int = 10000,
        allow_http: bool = False,
        allow_private_network: bool = False,
        session: requests.Session | None = None,
        dns_resolver: Callable[[str, int], list[str]] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.allow_http = bool(allow_http)
        self.allow_private_network = bool(allow_private_network)
        self._dns_resolver = dns_resolver
        self.endpoint_url = validate_telemetry_endpoint_url(
            endpoint_url,
            allow_http=self.allow_http,
            allow_private_network=self.allow_private_network,
            resolve_dns=(session is None or dns_resolver is not None),
            dns_resolver=dns_resolver,
        )
        self.source_id = source_id
        self.source_type = "http_api"
        self.is_synthetic = False
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.auth_token = auth_token
        self.auth_header = auth_header
        self.auth_scheme = auth_scheme
        self.records_key = records_key
        self.max_records = int(max_records)
        self._session = session

    def _build_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.auth_token:
            val = f"{self.auth_scheme} {self.auth_token}".strip() if self.auth_scheme else self.auth_token
            headers[self.auth_header] = val
        return headers

    def _fetch_payload(self, params: dict[str, Any] | None = None) -> tuple[Any, str]:
        _, pinned_ip, host_header = resolve_and_pin_telemetry_endpoint(
            self.endpoint_url,
            allow_http=self.allow_http,
            allow_private_network=self.allow_private_network,
            resolve_dns=(self._session is None or self._dns_resolver is not None),
            dns_resolver=self._dns_resolver,
        )
        headers = self._build_headers()
        target_url = self.endpoint_url
        owns_session = self._session is None
        sess = requests.Session() if owns_session else self._session
        assert sess is not None
        try:
            if owns_session and pinned_ip is not None:
                parsed = urlparse(self.endpoint_url)
                ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
                netloc = f"{ip_host}:{parsed.port}" if parsed.port else ip_host
                target_url = urlunparse(parsed._replace(netloc=netloc))
                headers["Host"] = host_header
                if parsed.scheme.lower() == "https" and parsed.hostname:
                    sess.mount("https://", _PinnedTLSAdapter(server_hostname=parsed.hostname))

            last_exc: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    get_kwargs: dict[str, Any] = {
                        "params": params,
                        "headers": headers,
                        "timeout": self.timeout_seconds,
                    }
                    if owns_session:
                        get_kwargs["allow_redirects"] = False
                    resp = sess.get(target_url, **get_kwargs)
                    if 300 <= resp.status_code < 400:
                        raise TelemetrySourceUnavailableError(
                            f"Telemetry HTTP source attempted redirect ({resp.status_code}), which is disallowed."
                        )
                    if resp.status_code >= 500:
                        raise TelemetrySourceUnavailableError(
                            f"Telemetry HTTP source returned {resp.status_code}."
                        )
                    if resp.status_code >= 400:
                        raise TelemetrySourceUnavailableError(
                            f"Telemetry HTTP source rejected request with status {resp.status_code}."
                        )
                    raw_bytes = resp.content or resp.text.encode("utf-8")
                    checksum = hashlib.sha256(raw_bytes).hexdigest()
                    try:
                        payload = resp.json()
                    except ValueError as exc:
                        raise TelemetrySourceUnavailableError("Telemetry HTTP source returned invalid JSON.") from exc
                    return payload, checksum
                except (requests.RequestException, TelemetrySourceUnavailableError) as exc:
                    last_exc = exc
                    # Do not retry client 4xx or disallowed redirect errors
                    if isinstance(exc, TelemetrySourceUnavailableError) and (
                        "rejected request" in str(exc) or "disallowed" in str(exc)
                    ):
                        raise
                    if attempt < self.max_retries and self.retry_backoff_seconds > 0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
            raise TelemetrySourceUnavailableError(
                f"Telemetry HTTP source unavailable after {self.max_retries + 1} attempts: {last_exc}"
            ) from last_exc
        finally:
            if owns_session:
                sess.close()

    def ingest(
        self,
        facility_id: str,
        declared_power_unit: str = "kW",
        expected_power_unit: str = "kW",
        source_timezone: str = "UTC",
        target_frequency: str = "1h",
        mode: str = "strict",
        start_time: str | None = None,
        end_time: str | None = None,
        mapping: TelemetryMappingConfig | None = None,
        required_columns: tuple[str, ...] = ("timestamp", "facility_id", "facility_power_kw"),
    ) -> tuple[pd.DataFrame, TelemetryIngestionReport, TelemetryQualityReport]:
        params: dict[str, Any] = {"facility_id": facility_id}
        if start_time:
            params["start_time"] = start_time
        if end_time:
            params["end_time"] = end_time

        payload, checksum = self._fetch_payload(params=params)
        if isinstance(payload, dict) and self.records_key:
            records = payload.get(self.records_key)
        else:
            records = payload

        if not isinstance(records, list):
            raise ValueError("HTTP telemetry payload must contain a JSON list of records.")
        if len(records) > self.max_records:
            raise ValueError(f"HTTP telemetry record count ({len(records)}) exceeds max_records ({self.max_records}).")
        if not records:
            raise ValueError("HTTP telemetry source returned 0 records.")

        raw_df = apply_telemetry_mapping(pd.DataFrame(records), mapping)
        total_rows = int(len(raw_df))

        accepted, rejected, warnings, errors = validate_telemetry_dataframe(
            raw_df,
            required_columns=required_columns,
            expected_power_unit=expected_power_unit,
            declared_power_unit=declared_power_unit,
            mode=mode,
        )
        if accepted.empty:
            raise ValueError("No valid telemetry records remained after validation.")

        aligned, q_report = align_telemetry_timestamps(
            accepted,
            facility_id=facility_id,
            timestamp_col="timestamp",
            source_timezone=source_timezone,
            target_frequency=target_frequency,
        )

        ing_report = TelemetryIngestionReport(
            source_identifier=mapping.source_id if mapping else self.source_id,
            schema_version=TELEMETRY_SCHEMA_VERSION,
            validation_mode=mode,
            record_count=total_rows,
            accepted_record_count=int(len(accepted)),
            rejected_record_count=int(len(rejected)),
            missing_interval_count=q_report.n_missing_intervals,
            duplicate_count=q_report.duplicate_timestamps_resolved,
            timestamp_start=str(aligned["timestamp"].min()),
            timestamp_end=str(aligned["timestamp"].max()),
            unit_metadata={"power": expected_power_unit, "source_type": self.source_type},
            timezone_assumption=f"{source_timezone} -> UTC",
            is_synthetic=False,
            file_checksum_sha256=checksum,
            validation_warnings=warnings,
            validation_errors=errors,
        )
        return aligned, ing_report, q_report
