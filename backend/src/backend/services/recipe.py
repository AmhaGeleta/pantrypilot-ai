from sqlalchemy.orm import Session

from sqlalchemy.exc import IntegrityError

from backend.models.recipe import Recipe
from backend.models.recipe_ingredient import RecipeIngredient

from backend.repositories.recipe import RecipeRepository
from backend.repositories.ingredient import IngredientRepository
from backend.repositories.user import UserRepository

from backend.schemas.recipe import (
    RecipeCreate,
    RecipeUpdate,
    RecipeIngredientsUpdate,
)

class UserNotFoundError(Exception):
    pass


class IngredientNotFoundError(Exception):
    pass


class RecipeNotFoundError(Exception):
    pass


class RecipeInUseError(Exception):
    pass


class RecipeService:
    def __init__(self, db: Session):
        self.recipe_repository = RecipeRepository(db)
        self.ingredient_repository = IngredientRepository(db)
        self.user_repository = UserRepository(db)
        self.db = db

    def create_recipe(self, recipe_data: RecipeCreate) -> Recipe:
        try:
            # Validate recipe owner
            user = self.user_repository.get_by_id(recipe_data.user_id)

            if user is None:
                raise UserNotFoundError("User does not exist")

            # Validate all referenced ingredients
            recipe_ingredients = []

            for ingredient_data in recipe_data.ingredients:
                ingredient = self.ingredient_repository.get_by_id(
                    ingredient_data.ingredient_id
                )

                if ingredient is None:
                    raise IngredientNotFoundError(
                        f"Ingredient {ingredient_data.ingredient_id} does not exist"
                    )

                recipe_ingredients.append(
                    RecipeIngredient(
                        ingredient_id=ingredient_data.ingredient_id,
                        quantity=ingredient_data.quantity,
                        unit=ingredient_data.unit,
                    )
                )

            # Construct Recipe entity
            recipe = Recipe(
                user_id=recipe_data.user_id,
                source=recipe_data.source,
                title=recipe_data.title,
                description=recipe_data.description,
                instructions=recipe_data.instructions,
                prep_time_minutes=recipe_data.prep_time_minutes,
                cook_time_minutes=recipe_data.cook_time_minutes,
                servings=recipe_data.servings,
                recipe_ingredients=recipe_ingredients,
            )

            # Persist recipe and associated ingredients
            recipe = self.recipe_repository.create(recipe)
            recipe_id = recipe.id

            self.db.commit()

            # Retrieve complete relationship graph
            created_recipe = self.recipe_repository.get_by_id(
                recipe_id,
                recipe_data.user_id,
            )

            if created_recipe is None:
                raise RuntimeError("Created recipe could not be retrieved")

            return created_recipe

        except Exception:
            self.db.rollback()
            raise

    def get_recipes(self, user_id: int) -> list[Recipe]:
        user = self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User does not exist")

        return self.recipe_repository.get_by_user_id(user_id)

    def get_recipe_by_id(self, recipe_id: int, user_id: int) -> Recipe:
        recipe = self.recipe_repository.get_by_id(
            recipe_id,
            user_id,
        )

        if recipe is None:
            raise RecipeNotFoundError("Recipe does not exist")

        return recipe

    def update_recipe(
        self,
        recipe_id: int,
        user_id: int,
        update_data: RecipeUpdate,
    ) -> Recipe:

        recipe = self.recipe_repository.get_by_id(
            recipe_id,
            user_id,
        )

        if recipe is None:
            raise RecipeNotFoundError("Recipe does not exist")

        update_values = update_data.model_dump(exclude_unset=True)

        if not update_values:
            raise ValueError("At least one field must be provided")

        try:
            recipe = self.recipe_repository.update(
                recipe,
                update_values,
            )

            self.db.commit()

            updated_recipe = self.recipe_repository.get_by_id(
                recipe_id,
                user_id,
            )

            if updated_recipe is None:
                raise RuntimeError("Updated recipe could not be retrieved")

            return updated_recipe

        except Exception:
            self.db.rollback()
            raise
    
    def replace_recipe_ingredients(
        self,
        recipe_id: int,
        user_id: int,
        ingredient_data: RecipeIngredientsUpdate,
    ) -> Recipe:

        recipe = self.recipe_repository.get_by_id(
            recipe_id,
            user_id,
        )

        if recipe is None:
            raise RecipeNotFoundError("Recipe does not exist")

        try:
            new_ingredients = []

            for ingredient in ingredient_data.ingredients:
                existing_ingredient = self.ingredient_repository.get_by_id(
                    ingredient.ingredient_id
                )

                if existing_ingredient is None:
                    raise IngredientNotFoundError(
                        f"Ingredient {ingredient.ingredient_id} does not exist"
                    )

                new_ingredients.append(
                    RecipeIngredient(
                        ingredient_id=ingredient.ingredient_id,
                        quantity=ingredient.quantity,
                        unit=ingredient.unit,
                    )
                )

            self.recipe_repository.replace_ingredients(
                recipe,
                new_ingredients,
            )

            self.db.commit()

            updated_recipe = self.recipe_repository.get_by_id(
                recipe_id,
                user_id,
            )

            if updated_recipe is None:
                raise RuntimeError("Updated recipe could not be retrieved")

            return updated_recipe

        except Exception:
            self.db.rollback()
            raise

    def delete_recipe(self, recipe_id: int, user_id: int) -> None:
        recipe = self.recipe_repository.get_by_id(
            recipe_id,
            user_id,
        )

        if recipe is None:
            raise RecipeNotFoundError("Recipe does not exist")

        try:
            self.recipe_repository.delete(recipe)
            self.db.commit()

        except IntegrityError as exc:
            self.db.rollback()
            raise RecipeInUseError(
                "Recipe is currently used in a meal plan and cannot be deleted"
            ) from exc

        except Exception:
            self.db.rollback()
            raise