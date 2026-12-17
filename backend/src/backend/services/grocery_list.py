
from sqlalchemy.orm import Session

from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem

from backend.repositories.grocery_list import GroceryListRepository
from backend.repositories.grocery_list_item import GroceryListItemRepository
from backend.repositories.ingredient import IngredientRepository
from backend.repositories.meal_plan import MealPlanRepository
from backend.repositories.user import UserRepository

from backend.services.recipe import IngredientNotFoundError

from backend.schemas.grocery_list import (
    GroceryListCreate,
    GroceryListUpdate,
    GroceryListItemCreate,
    GroceryListItemUpdate,
)

class UserNotFoundError(Exception):
    pass


class MealPlanNotFoundError(Exception):
    pass


class GroceryListNotFoundError(Exception):
    pass


class GroceryListItemNotFoundError(Exception):
    pass


class GroceryListService:
    def __init__(self, db: Session):
        self.grocery_list_repository = GroceryListRepository(db)
        self.grocery_list_item_repository = GroceryListItemRepository(db)
        self.meal_plan_repository = MealPlanRepository(db)
        self.user_repository = UserRepository(db)
        self.ingredient_repository = IngredientRepository(db)
        self.db = db

    def create_grocery_list(
        self,
        grocery_list_data: GroceryListCreate,
    ) -> GroceryList:

        try:
            # Validate grocery list owner.
            user = self.user_repository.get_by_id(
                grocery_list_data.user_id
            )

            if user is None:
                raise UserNotFoundError("User does not exist")

            # Validate meal plan ownership when provided.
            if grocery_list_data.meal_plan_id is not None:
                meal_plan = self.meal_plan_repository.get_by_id(
                    grocery_list_data.meal_plan_id,
                    grocery_list_data.user_id,
                )

                if meal_plan is None:
                    raise MealPlanNotFoundError(
                        "Meal plan does not exist or does not belong to this user"
                    )

            # Construct GroceryList entity.
            grocery_list = GroceryList(
                user_id=grocery_list_data.user_id,
                meal_plan_id=grocery_list_data.meal_plan_id,
                name=grocery_list_data.name,
            )

            # Persist grocery list.
            grocery_list = self.grocery_list_repository.create(
                grocery_list
            )

            grocery_list_id = grocery_list.id

            self.db.commit()

            # Retrieve complete relationship graph.
            created_grocery_list = (
                self.grocery_list_repository.get_by_id(
                    grocery_list_id,
                    grocery_list_data.user_id,
                )
            )

            if created_grocery_list is None:
                raise RuntimeError(
                    "Created grocery list could not be retrieved"
                )

            return created_grocery_list

        except Exception:
            self.db.rollback()
            raise


    def get_grocery_lists(
        self,
        user_id: int,
    ) -> list[GroceryList]:

        user = self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User does not exist")

        return self.grocery_list_repository.get_by_user_id(
            user_id
        )


    def get_grocery_list_by_id(
        self,
        grocery_list_id: int,
        user_id: int,
    ) -> GroceryList:

        grocery_list = self.grocery_list_repository.get_by_id(
            grocery_list_id,
            user_id,
        )

        if grocery_list is None:
            raise GroceryListNotFoundError(
                "Grocery list does not exist or does not belong to this user"
            )

        return grocery_list


    def update_grocery_list(
        self,
        grocery_list_id: int,
        user_id: int,
        grocery_list_data: GroceryListUpdate,
    ) -> GroceryList:

        try:
            grocery_list = self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

            update_values = grocery_list_data.model_dump(
                exclude_unset=True
            )

            if not update_values:
                raise ValueError("No fields provided for update")

            self.grocery_list_repository.update(
                grocery_list,
                update_values,
            )

            self.db.commit()

            return self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

        except Exception:
            self.db.rollback()
            raise

    
    def delete_grocery_list(
        self,
        grocery_list_id: int,
        user_id: int,
    ) -> None:

        try:
            grocery_list = self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

            self.grocery_list_repository.delete(
                grocery_list
            )

            self.db.commit()

        except Exception:
            self.db.rollback()
            raise

    def add_grocery_list_item(
        self,
        grocery_list_id: int,
        user_id: int,
        item_data: GroceryListItemCreate,
    ) -> GroceryList:

        try:
            # Validate grocery list existence and ownership.
            grocery_list = self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

            # Validate ingredient existence.
            ingredient = self.ingredient_repository.get_by_id(
                item_data.ingredient_id
            )

            if ingredient is None:
                raise IngredientNotFoundError(
                    "Ingredient does not exist"
                )

            # Construct grocery list item.
            item = GroceryListItem(
                grocery_list_id=grocery_list.id,
                ingredient_id=item_data.ingredient_id,
                quantity=item_data.quantity,
                unit=item_data.unit,
            )

            # Persist grocery list item.
            self.grocery_list_item_repository.create(item)

            self.db.commit()

            # Retrieve updated grocery list.
            return self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

        except Exception:
            self.db.rollback()
            raise
    

    def update_grocery_list_item(
        self,
        grocery_list_id: int,
        item_id: int,
        user_id: int,
        item_data: GroceryListItemUpdate,
    ) -> GroceryList:

        try:
            # Validate grocery list existence and ownership.
            self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

            # Validate item existence and list association.
            item = self.grocery_list_item_repository.get_by_id(
                item_id,
                grocery_list_id,
            )

            if item is None:
                raise GroceryListItemNotFoundError(
                    "Grocery list item does not exist"
                )

            # Extract fields provided in the request.
            update_values = item_data.model_dump(
                exclude_unset=True
            )

            if not update_values:
                raise ValueError("No fields provided for update")

            # Validate ingredient if it is being updated.
            if "ingredient_id" in update_values:
                ingredient = self.ingredient_repository.get_by_id(
                    update_values["ingredient_id"]
                )

                if ingredient is None:
                    raise IngredientNotFoundError(
                        "Ingredient does not exist"
                    )

            # Update grocery list item.
            self.grocery_list_item_repository.update(
                item,
                update_values,
            )

            self.db.commit()

            # Retrieve updated grocery list.
            return self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

        except Exception:
            self.db.rollback()
            raise


    def delete_grocery_list_item(
        self,
        grocery_list_id: int,
        item_id: int,
        user_id: int,
    ) -> GroceryList:

        try:
            # Validate grocery list existence and ownership.
            self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

            # Validate item existence and list association.
            item = self.grocery_list_item_repository.get_by_id(
                item_id,
                grocery_list_id,
            )

            if item is None:
                raise GroceryListItemNotFoundError(
                    "Grocery list item does not exist"
                )

            # Delete grocery list item.
            self.grocery_list_item_repository.delete(item)

            self.db.commit()

            # Retrieve updated grocery list.
            return self.get_grocery_list_by_id(
                grocery_list_id,
                user_id,
            )

        except Exception:
            self.db.rollback()
            raise


    