"""Atomic persistent daily token reservations."""
from alembic import op
import sqlalchemy as sa

revision = "004_token_budget"
down_revision = "003_request_lifecycle"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "token_budgets",
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("scope", sa.String(100), nullable=False),
        sa.Column("reserved_tokens", sa.BigInteger(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("day", "scope"),
        sa.CheckConstraint("reserved_tokens >= 0", name="ck_token_budget_nonnegative"),
    )
    op.add_column("chat_messages", sa.Column(
        "reserved_tokens", sa.BigInteger(), server_default="0", nullable=False,
    ))


def downgrade():
    op.drop_column("chat_messages", "reserved_tokens")
    op.drop_table("token_budgets")
