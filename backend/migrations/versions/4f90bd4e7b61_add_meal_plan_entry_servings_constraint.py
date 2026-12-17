
"""add meal plan entry servings constraint

Revision ID: 4f90bd4e7b61
Revises: 8239ebdb5052
Create Date: 2026-12-12 07:49:05.231435
"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4f90bd4e7b61"
down_revision: Union[str, Sequence[str], None] = "8239ebdb5052"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_check_constraint(
        "ck_meal_plan_entry_servings_positive",
        "meal_plan_entries",
        "servings >= 1",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_meal_plan_entry_servings_positive",
        "meal_plan_entries",
        type_="check",
    )
