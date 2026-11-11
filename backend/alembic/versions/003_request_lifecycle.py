"""Durable terminal states and a single current vote per owner/message."""
from alembic import op
import sqlalchemy as sa

revision = "003_request_lifecycle"
down_revision = "002_verified_session_owners"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("chat_messages", sa.Column("request_id", sa.String(36), nullable=True))
    op.add_column("chat_messages", sa.Column("release_id", sa.String(64), nullable=True))
    # Historical messages represent completed answers; preserve their contents.
    op.add_column("chat_messages", sa.Column(
        "status", sa.String(16), server_default="succeeded", nullable=False,
    ))
    op.add_column("chat_messages", sa.Column("error_code", sa.String(50), nullable=True))
    op.add_column("chat_messages", sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
    op.create_unique_constraint("uq_chat_messages_request_id", "chat_messages", ["request_id"])
    op.create_check_constraint(
        "ck_chat_message_status", "chat_messages",
        "status IN ('pending','succeeded','failed','cancelled')",
    )
    # Fail rather than silently discard pre-existing duplicate feedback.
    # The deployment runbook provides the duplicate preflight query.
    op.create_unique_constraint(
        "uq_feedback_message_user", "user_feedbacks", ["message_id", "user_id"],
    )


def downgrade():
    op.drop_constraint("uq_feedback_message_user", "user_feedbacks", type_="unique")
    op.drop_constraint("ck_chat_message_status", "chat_messages", type_="check")
    op.drop_constraint("uq_chat_messages_request_id", "chat_messages", type_="unique")
    for name in ["completed_at", "error_code", "status", "release_id", "request_id"]:
        op.drop_column("chat_messages", name)
