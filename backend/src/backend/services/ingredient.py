from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.models.ingredient import Ingredient
from backend.repositories.ingredient import IngredientRepository
from backend.schemas.ingredient import IngredientCreate


class DuplicateIngredientError(Exception):
    pass


class IngredientService:

    def __init__(self, db: Session):
        self.repository = IngredientRepository(db)
        self.db = db

    def create_ingredient(
        self,
        ingredient_data: IngredientCreate,
    ) -> Ingredient:
        try:
            ingredient = Ingredient(
                name=ingredient_data.name,
                category=ingredient_data.category,
                default_unit=ingredient_data.default_unit,
            )

            ingredient = self.repository.create(ingredient)

            self.db.commit()

            return ingredient

        except IntegrityError as exc:
            self.db.rollback()

            raise DuplicateIngredientError(
                "Ingredient already exists"
            ) from exc

        except Exception:
            self.db.rollback()
            raise

    def get_ingredients(self) -> list[Ingredient]:
        return self.repository.get_all()

    def get_ingredient_by_id(
        self,
        ingredient_id: int,
    ) -> Ingredient | None:
        return self.repository.get_by_id(ingredient_id)