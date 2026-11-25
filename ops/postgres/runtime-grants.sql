-- Apply after migrations to a newly provisioned, non-owner runtime role.
-- These grants are additive: audit PUBLIC, membership and ownership separately.
-- psql variables schema/runtime_role are quoted identifiers, never credentials.
GRANT USAGE ON SCHEMA :"schema" TO :"runtime_role";
GRANT SELECT, INSERT ON :"schema".chat_sessions, :"schema".chat_messages,
    :"schema".user_feedbacks, :"schema".token_budgets TO :"runtime_role";
GRANT UPDATE (updated_at) ON :"schema".chat_sessions TO :"runtime_role";
GRANT UPDATE (status, answer, model_used, latency_ms, sub_queries, source_count,
    source_ids, source_scores, completed_at, error_code)
    ON :"schema".chat_messages TO :"runtime_role";
GRANT UPDATE (vote, comment) ON :"schema".user_feedbacks TO :"runtime_role";
GRANT UPDATE (reserved_tokens) ON :"schema".token_budgets TO :"runtime_role";
GRANT SELECT ON :"schema".evaluation_logs TO :"runtime_role";
