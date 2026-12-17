
from sqlalchemy.orm import Session

from backend.models.pantry_item import PantryItem
from backend.repositories.ingredient import IngredientRepository
from backend.repositories.pantry_item import PantryItemRepository
from backend.repositories.user import UserRepository
from backend.schemas.pantry_item import (
    PantryItemCreate,
    PantryItemUpdate,
)


class UserNotFoundError(Exception):
    pass


class IngredientNotFoundError(Exception):
    pass


class PantryItemNotFoundError(Exception):
    pass


class PantryItemService:

    def __init__(self, db: Session):
        self.pantry_item_repository = PantryItemRepository(db)
        self.ingredient_repository = IngredientRepository(db)
        self.user_repository = UserRepository(db)
        self.db = db

    def create_pantry_item(
        self,
        pantry_item_data: PantryItemCreate,
    ) -> PantryItem:

        try:
            user = self.user_repository.get_by_id(pantry_item_data.user_id)

            if user is None:
                raise UserNotFoundError("User does not exist")

            ingredient = self.ingredient_repository.get_by_id(
                pantry_item_data.ingredient_id
            )

            if ingredient is None:
                raise IngredientNotFoundError("Ingredient does not exist")

            pantry_item = PantryItem(
                user_id=pantry_item_data.user_id,
                ingredient_id=pantry_item_data.ingredient_id,
                quantity=pantry_item_data.quantity,
                unit=pantry_item_data.unit,
                expiration_date=pantry_item_data.expiration_date,
            )

            pantry_item = self.pantry_item_repository.create(
                pantry_item
            )

            self.db.commit()

            return pantry_item

        except Exception:
            self.db.rollback()
            raise

    def get_pantry_items(self, user_id: int) -> list[PantryItem]:
        user = self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User does not exist")

        return self.pantry_item_repository.get_by_user_id(user_id)

    def get_pantry_item_by_id(
        self,
        pantry_item_id: int,
        user_id: int,
    ) -> PantryItem:

        pantry_item = self.pantry_item_repository.get_by_id(
            pantry_item_id,
            user_id,
        )

        if pantry_item is None:
            raise PantryItemNotFoundError(
                "Pantry item does not exist"
            )

        return pantry_item


    def update_pantry_item(
        self,
        pantry_item_id: int,
        user_id: int,
        update_data: PantryItemUpdate,
    ) -> PantryItem:

        pantry_item = self.pantry_item_repository.get_by_id(
            pantry_item_id,
            user_id,
        )

        if pantry_item is None:
            raise PantryItemNotFoundError(
                "Pantry item does not exist"
            )

        update_values = update_data.model_dump(exclude_unset=True)

        if not update_values:
            raise ValueError("At least one field must be provided")

        try:
            pantry_item = self.pantry_item_repository.update(
                pantry_item,
                update_values,
            )

            self.db.commit()

            return pantry_item

        except Exception:
            self.db.rollback()
            raise
    def delete_pantry_item(
        self,
        pantry_item_id: int,
        user_id: int,
    ) -> None:

        pantry_item = self.pantry_item_repository.get_by_id(
            pantry_item_id,
            user_id,
        )

        if pantry_item is None:
            raise PantryItemNotFoundError(
                "Pantry item does not exist"
            )

        try:
            self.pantry_item_repository.delete(pantry_item)

            self.db.commit()

        except Exception:
            self.db.rollback()
            raise