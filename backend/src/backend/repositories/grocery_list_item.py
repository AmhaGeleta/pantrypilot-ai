from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.models.grocery_list_item import GroceryListItem


class GroceryListItemRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(
        self,
        item_id: int,
        grocery_list_id: int,
    ) -> GroceryListItem | None:

        statement = (
            select(GroceryListItem)
            .options(
                selectinload(GroceryListItem.ingredient)
            )
            .where(
                GroceryListItem.id == item_id,
                GroceryListItem.grocery_list_id == grocery_list_id,
            )
        )

        return self.db.scalars(statement).first()

    def create(
        self,
        item: GroceryListItem,
    ) -> GroceryListItem:

        self.db.add(item)
        self.db.flush()
        self.db.refresh(item)

        return item

    def update(
        self,
        item: GroceryListItem,
        update_data: dict[str, object],
    ) -> GroceryListItem:

        allowed_fields = {
            "ingredient_id",
            "quantity",
            "unit",
        }

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(
                    f"Invalid GroceryListItem field: {field}"
                )

            setattr(item, field, value)

        self.db.flush()
        self.db.refresh(item)

        return item

    def delete(
        self,
        item: GroceryListItem,
    ) -> None:

        self.db.delete(item)
        self.db.flush()
    
    