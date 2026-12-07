"""Phase 10 tests for RuntimeConfig validation, secrets hygiene, and Docker artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from energicore.config.runtime import load_runtime_config


def test_runtime_config_dev_defaults_and_redaction() -> None:
    cfg = load_runtime_config(env={})
    assert cfg.environment == "development"
    assert cfg.require_api_key is False
    assert cfg.api_key is None
    assert cfg.max_request_bytes == 10 * 1024 * 1024
    summary = cfg.redacted_summary()
    assert summary["api_key_configured"] is False
    assert "api_key" not in summary


def test_runtime_config_production_guardrails() -> None:
    with pytest.raises(ValueError, match="ENERGICORE_API_KEY must be set"):
        load_runtime_config(env={"ENERGICORE_ENV": "production"})

    with pytest.raises(ValueError, match="Wildcard CORS"):
        load_runtime_config(
            env={
                "ENERGICORE_ENV": "production",
                "ENERGICORE_API_KEY": "test-only-key-value",
                "ENERGICORE_CORS_ORIGINS": "*",
            }
        )

    prod_cfg = load_runtime_config(
        env={
            "ENERGICORE_ENV": "production",
            "ENERGICORE_API_KEY": "test-only-key-value",
            "ENERGICORE_CORS_ORIGINS": "https://ops.example.com",
        }
    )
    assert prod_cfg.require_api_key is True
    assert prod_cfg.cors_origins == ("https://ops.example.com",)
    summary = prod_cfg.redacted_summary()
    assert summary["api_key_configured"] is True
    assert "test-only-key-value" not in str(summary)


def test_runtime_config_rejects_invalid_numbers_and_env() -> None:
    with pytest.raises(ValueError, match="Invalid ENERGICORE_ENV"):
        load_runtime_config(env={"ENERGICORE_ENV": "staging_unknown"})
    with pytest.raises(ValueError, match="must be an integer"):
        load_runtime_config(env={"ENERGICORE_RATE_LIMIT_RPM": "abc"})
    with pytest.raises(ValueError, match="must be >= 1024"):
        load_runtime_config(env={"ENERGICORE_MAX_REQUEST_BYTES": "10"})


def test_docker_and_env_example_static_hardening() -> None:
    root = Path(__file__).resolve().parents[1]
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "USER energicore" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "libgomp1" in dockerfile
    assert "/app/data/operations" in dockerfile

    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    api_svc = compose["services"]["energicore-api"]
    assert "healthcheck" in api_svc
    assert "no-new-privileges:true" in api_svc["security_opt"]
    assert any("energicore_operations:/app/data/operations" in v for v in api_svc["volumes"])
    assert compose["services"]["prometheus"]["depends_on"]["energicore-api"]["condition"] == "service_healthy"
    assert compose["services"]["grafana"]["depends_on"]["prometheus"]["condition"] == "service_healthy"

    env_example = (root / ".env.example").read_text(encoding="utf-8")
    assert "ENERGICORE_ENV=development" in env_example
    assert "ENERGICORE_API_KEY=" in env_example
