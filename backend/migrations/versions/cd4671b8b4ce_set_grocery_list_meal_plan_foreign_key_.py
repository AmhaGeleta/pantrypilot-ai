"""set grocery list meal plan foreign key null on delete

Revision ID: cd4671b8b4ce
Revises: 4f90bd4e7b61
Create Date: 2026-12-13 05:09:16.739784

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'cd4671b8b4ce'
down_revision: Union[str, Sequence[str], None] = '4f90bd4e7b61'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint(
        op.f('grocery_lists_meal_plan_id_fkey'),
        'grocery_lists',
        type_='foreignkey',
    )

    op.create_foreign_key(
        'fk_grocery_lists_meal_plan_id_meal_plans',
        'grocery_lists',
        'meal_plans',
        ['meal_plan_id'],
        ['id'],
        ondelete='SET NULL',
    )


def downgrade() -> None:
    op.drop_constraint(
        'fk_grocery_lists_meal_plan_id_meal_plans',
        'grocery_lists',
        type_='foreignkey',
    )

    op.create_foreign_key(
        op.f('grocery_lists_meal_plan_id_fkey'),
        'grocery_lists',
        'meal_plans',
        ['meal_plan_id'],
        ['id'],
    )
