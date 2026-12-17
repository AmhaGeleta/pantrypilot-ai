"""add recipe and meal plan constraints

Revision ID: 8239ebdb5052
Revises: 95be4d8eb8f3
Create Date: 2026-12-12 05:11:37.776740

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8239ebdb5052'
down_revision: Union[str, Sequence[str], None] = '95be4d8eb8f3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    # Add source column to recipes
    op.add_column(
        "recipes",
        sa.Column(
            "source",
            sa.String(length=20),
            server_default="user",
            nullable=False,
        ),
    )

    # Recipe constraints
    op.create_check_constraint(
        "ck_recipe_valid_source",
        "recipes",
        "source IN ('user', 'ai')",
    )

    op.create_check_constraint(
        "ck_recipe_prep_time_nonnegative",
        "recipes",
        "prep_time_minutes >= 0",
    )

    op.create_check_constraint(
        "ck_recipe_cook_time_nonnegative",
        "recipes",
        "cook_time_minutes >= 0",
    )

    op.create_check_constraint(
        "ck_recipe_servings_positive",
        "recipes",
        "servings >= 1",
    )

    # RecipeIngredient constraint
    op.create_check_constraint(
        "ck_recipe_ingredient_quantity_positive",
        "recipe_ingredients",
        "quantity > 0",
    )

    # MealPlan constraint
    op.create_check_constraint(
        "ck_meal_plan_valid_date_range",
        "meal_plans",
        "end_date >= start_date",
    )

def downgrade() -> None:
    """Downgrade schema."""

    op.drop_constraint(
        "ck_meal_plan_valid_date_range",
        "meal_plans",
        type_="check",
    )

    op.drop_constraint(
        "ck_recipe_ingredient_quantity_positive",
        "recipe_ingredients",
        type_="check",
    )

    op.drop_constraint(
        "ck_recipe_servings_positive",
        "recipes",
        type_="check",
    )

    op.drop_constraint(
        "ck_recipe_cook_time_nonnegative",
        "recipes",
        type_="check",
    )

    op.drop_constraint(
        "ck_recipe_prep_time_nonnegative",
        "recipes",
        type_="check",
    )

    op.drop_constraint(
        "ck_recipe_valid_source",
        "recipes",
        type_="check",
    )

    op.drop_column("recipes", "source")