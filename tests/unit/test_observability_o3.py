"""Unit tests for O3 structured JSON logging, secret redaction, tracing, and RED/TTFT metrics."""
import json
import logging

import yaml

from core.logging import JsonLogFormatter, bind_log_context, redact_secrets
from core.metrics import (
    rag_degraded_total,
    rag_estimated_cost_usd_total,
    rag_request_duration_seconds,
    rag_requests_total,
    rag_tokens_total,
    rag_ttft_seconds,
)
from core.tracing import new_trace_id, start_span


def test_json_log_formatter_includes_correlation_and_redacts_secrets():
    formatter = JsonLogFormatter()
    with bind_log_context(request_id="req-123", trace_id="trc-456", release_id="rel-789"):
        record = logging.LogRecord(
            name="AskRouter",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="DB failed postgresql://user:supersecret@ep-1.neon.tech/db Bearer sk-or-v1-abcdefghijkl1234",
            args=(),
            exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "ERROR"
    assert parsed["request_id"] == "req-123"
    assert parsed["trace_id"] == "trc-456"
    assert parsed["release_id"] == "rel-789"
    assert "supersecret" not in parsed["message"]
    assert "sk-or-v1-abcdefghijkl1234" not in parsed["message"]


def test_redact_secrets_masks_api_keys():
    raw = "key=AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz ghp_1234567890abcdef1234 hf_abcdef1234567890abcdef"
    masked = redact_secrets(raw)
    assert "AIzaSy" not in masked
    assert "ghp_" not in masked
    assert "hf_" not in masked


def test_tracing_span_and_metrics_register_cleanly():
    tid = new_trace_id()
    assert len(tid) == 32
    with bind_log_context(trace_id=tid):
        with start_span("retrieval", release_id="rel-1") as span_id:
            assert len(span_id) == 16
    rag_requests_total.labels(outcome="succeeded", degraded="false").inc(0)
    rag_request_duration_seconds.labels(outcome="succeeded").observe(0.5)
    rag_ttft_seconds.labels(model="test-model").observe(0.4)
    rag_degraded_total.labels(modality="rerank").inc(0)
    rag_tokens_total.labels(provider="google", model="gemini", direction="input").inc(0)
    rag_estimated_cost_usd_total.labels(provider="google", model="gemini").inc(0)


def test_observability_compose_and_alerts_yaml_valid():
    with open("ops/observability/docker-compose.yml", encoding="utf-8") as f:
        compose = yaml.safe_load(f)
    assert "prometheus" in compose["services"]
    assert "grafana" in compose["services"]
    with open("ops/observability/alerts.yml", encoding="utf-8") as f:
        alerts = yaml.safe_load(f)
    names = [r["alert"] for r in alerts["groups"][0]["rules"]]
    assert {"RagHighErrorRate", "RagHighTTFTP95", "RagProviderFallbackSpike", "RagDegradedRetrievalSpike"} <= set(names)
