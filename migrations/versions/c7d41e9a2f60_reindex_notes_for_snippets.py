"""reindex notes for snippets

Revision ID: c7d41e9a2f60
Revises: b3402a590bc5
Create Date: 2026-12-23 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'c7d41e9a2f60'
down_revision: Union[str, Sequence[str], None] = 'b3402a590bc5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Forget what was indexed, so the next vault sync indexes every note again.

    The sync skips notes whose file did not change, so points stored before the
    snippet (and tags and dates) were added to the payload would never get them.
    Only the sync state is cleared: notes and vectors stay, and each vector is
    overwritten in place.
    """
    op.execute("DELETE FROM notes_index")


def downgrade() -> None:
    """Do nothing: the sync state is rebuilt by the next vault sync."""
