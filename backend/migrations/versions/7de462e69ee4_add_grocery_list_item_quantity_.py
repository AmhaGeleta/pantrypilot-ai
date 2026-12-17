"""add grocery list item quantity constraint

Revision ID: 7de462e69ee4
Revises: cd4671b8b4ce
Create Date: 2026-12-14 06:42:27.387725

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = '7de462e69ee4'
down_revision: Union[str, Sequence[str], None] = 'cd4671b8b4ce'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    op.create_check_constraint(
        "ck_grocery_list_item_positive_quantity",
        "grocery_list_items",
        "quantity > 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_grocery_list_item_positive_quantity",
        "grocery_list_items",
        type_="check",
    )
