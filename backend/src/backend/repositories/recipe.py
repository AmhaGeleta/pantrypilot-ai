from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.models.recipe import Recipe
from backend.models.recipe_ingredient import RecipeIngredient


class RecipeRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(
        self,
        recipe_id: int,
        user_id: int,
    ) -> Recipe | None:
        statement = (
            select(Recipe)
            .options(
                selectinload(Recipe.recipe_ingredients).selectinload(
                    RecipeIngredient.ingredient
                )
            )
            .where(
                Recipe.id == recipe_id,
                Recipe.user_id == user_id,
            )
        )

        return self.db.scalars(statement).first()

    def get_by_user_id(self, user_id: int) -> list[Recipe]:
        statement = (
            select(Recipe)
            .options(
                selectinload(Recipe.recipe_ingredients).selectinload(
                    RecipeIngredient.ingredient
                )
            )
            .where(Recipe.user_id == user_id)
            .order_by(Recipe.id)
        )

        return list(self.db.scalars(statement).all())

    def create(self, recipe: Recipe) -> Recipe:
        self.db.add(recipe)
        self.db.flush()
        self.db.refresh(recipe)

        return recipe

    def update(
        self,
        recipe: Recipe,
        update_data: dict[str, object],
    ) -> Recipe:
        allowed_fields = {
            "title",
            "description",
            "instructions",
            "prep_time_minutes",
            "cook_time_minutes",
            "servings",
        }

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(f"Invalid Recipe field: {field}")

            setattr(recipe, field, value)

        self.db.flush()
        self.db.refresh(recipe)

        return recipe

    def replace_ingredients(
        self,
        recipe: Recipe,
        ingredients: list[RecipeIngredient],
    ) -> Recipe:
        recipe.recipe_ingredients = ingredients

        self.db.flush()
        self.db.refresh(recipe)

        return recipe

    def delete(self, recipe: Recipe) -> None:
        self.db.delete(recipe)
        self.db.flush()
