
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.pantry_item import PantryItem


class PantryItemRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, pantry_item: PantryItem) -> PantryItem:
        self.db.add(pantry_item)
        self.db.flush()
        self.db.refresh(pantry_item)

        return pantry_item

    def get_by_id(
        self,
        pantry_item_id: int,
        user_id: int,
    ) -> PantryItem | None:
        statement = select(PantryItem).where(
            PantryItem.id == pantry_item_id,
            PantryItem.user_id == user_id,
        )

        return self.db.scalars(statement).first()

    def get_by_user_id(self, user_id: int) -> list[PantryItem]:
        statement = (
            select(PantryItem)
            .where(PantryItem.user_id == user_id)
            .order_by(PantryItem.id)
        )

        return list(self.db.scalars(statement).all())

    def update(
        self,
        pantry_item: PantryItem,
        update_data: dict[str, object],
    ) -> PantryItem:
        allowed_fields = {"quantity", "unit", "expiration_date"}

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(f"Invalid PantryItem field: {field}")

            setattr(pantry_item, field, value)

        self.db.flush()
        self.db.refresh(pantry_item)

        return pantry_item

    def delete(self, pantry_item: PantryItem) -> None:
        self.db.delete(pantry_item)
        self.db.flush()
