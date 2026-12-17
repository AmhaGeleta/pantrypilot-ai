
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.models.meal_plan_entry import MealPlanEntry
from backend.models.recipe import Recipe
from backend.models.recipe_ingredient import RecipeIngredient


class MealPlanEntryRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(
        self,
        entry_id: int,
        meal_plan_id: int,
    ) -> MealPlanEntry | None:
        statement = (
            select(MealPlanEntry)
            .options(
                selectinload(MealPlanEntry.recipe)
                .selectinload(Recipe.recipe_ingredients)
                .selectinload(RecipeIngredient.ingredient)
            )
            .where(
                MealPlanEntry.id == entry_id,
                MealPlanEntry.meal_plan_id == meal_plan_id,
            )
        )

        return self.db.scalars(statement).first()

    def get_by_meal_plan_id(
        self,
        meal_plan_id: int,
    ) -> list[MealPlanEntry]:
        statement = (
            select(MealPlanEntry)
            .options(
                selectinload(MealPlanEntry.recipe)
                .selectinload(Recipe.recipe_ingredients)
                .selectinload(RecipeIngredient.ingredient)
            )
            .where(MealPlanEntry.meal_plan_id == meal_plan_id)
            .order_by(
                MealPlanEntry.scheduled_date,
                MealPlanEntry.id,
            )
        )

        return list(self.db.scalars(statement).all())

    def create(self, entry: MealPlanEntry) -> MealPlanEntry:
        self.db.add(entry)
        self.db.flush()
        self.db.refresh(entry)

        return entry

    def update(
        self,
        entry: MealPlanEntry,
        update_data: dict[str, object],
    ) -> MealPlanEntry:
        allowed_fields = {
            "recipe_id",
            "scheduled_date",
            "meal_type",
            "servings",
        }

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(f"Invalid MealPlanEntry field: {field}")

            setattr(entry, field, value)

        self.db.flush()
        self.db.refresh(entry)

        return entry

    def delete(self, entry: MealPlanEntry) -> None:
        self.db.delete(entry)
        self.db.flush()
