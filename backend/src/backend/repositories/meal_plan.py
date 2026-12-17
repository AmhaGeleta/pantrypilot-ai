from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.models.meal_plan import MealPlan
from backend.models.meal_plan_entry import MealPlanEntry
from backend.models.recipe import Recipe
from backend.models.recipe_ingredient import RecipeIngredient


class MealPlanRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(
        self,
        meal_plan_id: int,
        user_id: int,
    ) -> MealPlan | None:
        statement = (
            select(MealPlan)
            .options(
                selectinload(MealPlan.entries)
                .selectinload(MealPlanEntry.recipe)
                .selectinload(Recipe.recipe_ingredients)
                .selectinload(RecipeIngredient.ingredient)
            )
            .where(
                MealPlan.id == meal_plan_id,
                MealPlan.user_id == user_id,
            )
        )

        return self.db.scalars(statement).first()

    def get_by_user_id(self, user_id: int) -> list[MealPlan]:
        statement = (
            select(MealPlan)
            .options(
                selectinload(MealPlan.entries)
                .selectinload(MealPlanEntry.recipe)
                .selectinload(Recipe.recipe_ingredients)
                .selectinload(RecipeIngredient.ingredient)
            )
            .where(MealPlan.user_id == user_id)
            .order_by(MealPlan.start_date, MealPlan.id)
        )

        return list(self.db.scalars(statement).all())

    def create(self, meal_plan: MealPlan) -> MealPlan:
        self.db.add(meal_plan)
        self.db.flush()
        self.db.refresh(meal_plan)

        return meal_plan

    def update(
        self,
        meal_plan: MealPlan,
        update_data: dict[str, object],
    ) -> MealPlan:
        allowed_fields = {
            "name",
            "start_date",
            "end_date",
        }

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(f"Invalid MealPlan field: {field}")

            setattr(meal_plan, field, value)

        self.db.flush()
        self.db.refresh(meal_plan)

        return meal_plan

    def delete(self, meal_plan: MealPlan) -> None:
        self.db.delete(meal_plan)
        self.db.flush()
