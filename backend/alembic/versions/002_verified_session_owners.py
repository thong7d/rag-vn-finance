"""Separate signed guest ownership from legacy browser-supplied UUIDs."""
from alembic import op
import sqlalchemy as sa

revision = "002_verified_session_owners"
down_revision = "001_initial_schema"
branch_labels = None
depends_on = None


def upgrade():
    # Existing history stays unverified. Only server-created ORM rows opt in.
    op.add_column("chat_sessions", sa.Column("owner_verified", sa.Boolean(), nullable=False,
                                           server_default=sa.false()))


def downgrade():
    op.drop_column("chat_sessions", "owner_verified")
