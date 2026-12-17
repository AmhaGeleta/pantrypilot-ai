from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.ingredient import Ingredient


class IngredientRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, ingredient: Ingredient) -> Ingredient:
        self.db.add(ingredient)
        self.db.flush()
        self.db.refresh(ingredient)

        return ingredient

    def get_all(self) -> list[Ingredient]:
        statement = select(Ingredient).order_by(Ingredient.name)

        return list(self.db.scalars(statement).all())

    def get_by_id(self, ingredient_id: int) -> Ingredient | None:
        return self.db.get(Ingredient, ingredient_id)