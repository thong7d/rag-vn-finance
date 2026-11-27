"""
metrics.py — Custom Prometheus RED, TTFT, token, cost, fallback, and degraded metrics.
Labels are strictly bounded (no user_id, session_id, request_id, or question text).
"""

from prometheus_client import Counter, Histogram

# Request outcomes (succeeded, failed, cancelled, rejected)
rag_requests_total = Counter(
    "rag_requests_total",
    "Total RAG /api/ask requests by terminal outcome and degradation flag",
    ["outcome", "degraded"],
)

rag_request_duration_seconds = Histogram(
    "rag_request_duration_seconds",
    "End-to-end duration of RAG requests by terminal outcome",
    ["outcome"],
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0, 60.0, 90.0),
)

rag_ttft_seconds = Histogram(
    "rag_ttft_seconds",
    "Time to first token (TTFT) in seconds",
    ["model"],
    buckets=(0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0),
)

# Latency histograms
rag_embedding_latency_seconds = Histogram(
    "rag_embedding_latency_seconds",
    "Time to encode query embedding",
)

rag_retrieval_latency_seconds = Histogram(
    "rag_retrieval_latency_seconds",
    "Time per retrieval step",
    ["type"],  # dense, sparse, rerank
)

rag_generation_latency_seconds = Histogram(
    "rag_generation_latency_seconds",
    "Time for LLM generation",
    ["model"],
)

# Fallbacks, Decomposition, Degradation, Tokens, and Cost
rag_fallback_total = Counter(
    "rag_fallback_total",
    "Number of fallback events",
    ["from_model", "to_model"],
)

rag_decomposition_total = Counter(
    "rag_decomposition_total",
    "Number of decomposition usage",
    ["sub_query_count"],
)

rag_degraded_total = Counter(
    "rag_degraded_total",
    "Number of degraded retrieval stages",
    ["modality"],  # dense, sparse, rerank
)

rag_tokens_total = Counter(
    "rag_tokens_total",
    "Estimated or reported LLM tokens",
    ["provider", "model", "direction"],  # input, output
)

rag_estimated_cost_usd_total = Counter(
    "rag_estimated_cost_usd_total",
    "Estimated LLM API cost in USD",
    ["provider", "model"],
)
