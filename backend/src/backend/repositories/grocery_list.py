
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem


class GroceryListRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(
        self,
        grocery_list_id: int,
        user_id: int,
    ) -> GroceryList | None:
        statement = (
            select(GroceryList)
            .options(
                selectinload(GroceryList.items).selectinload(
                    GroceryListItem.ingredient
                )
            )
            .where(
                GroceryList.id == grocery_list_id,
                GroceryList.user_id == user_id,
            )
        )

        return self.db.scalars(statement).first()

    def get_by_user_id(
        self,
        user_id: int,
    ) -> list[GroceryList]:
        statement = (
            select(GroceryList)
            .options(
                selectinload(GroceryList.items).selectinload(
                    GroceryListItem.ingredient
                )
            )
            .where(GroceryList.user_id == user_id)
            .order_by(GroceryList.id)
        )

        return list(self.db.scalars(statement).all())

    def create(self, grocery_list: GroceryList) -> GroceryList:
        self.db.add(grocery_list)
        self.db.flush()
        self.db.refresh(grocery_list)

        return grocery_list

    def update(
        self,
        grocery_list: GroceryList,
        update_data: dict[str, object],
    ) -> GroceryList:
        allowed_fields = {"name"}

        for field, value in update_data.items():
            if field not in allowed_fields:
                raise ValueError(
                    f"Invalid GroceryList field: {field}"
                )

            setattr(grocery_list, field, value)

        self.db.flush()
        self.db.refresh(grocery_list)

        return grocery_list

    def delete(self, grocery_list: GroceryList) -> None:
        self.db.delete(grocery_list)
        self.db.flush()
