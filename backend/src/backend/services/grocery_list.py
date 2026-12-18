
from sqlalchemy.orm import Session

from datetime import date
from decimal import Decimal, ROUND_UP

from backend.domain.ingredient_aggregator import (
    IngredientRequirement,
    aggregate_ingredients,
)

from backend.domain.pantry_deduction import (
    PantryInventory,
    deduct_pantry_inventory,
)

from backend.repositories.pantry_item import (
    PantryItemRepository,
)

from backend.schemas.grocery_list import (
    GroceryListGenerateRequest,
)

from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem
from backend.models.meal_plan import MealPlan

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
        self.pantry_item_repository = PantryItemRepository(db)
        self.db = db


    def _extract_ingredient_requirements(
        self,
        meal_plan: MealPlan,
    ) -> list[IngredientRequirement]:

        requirements: list[IngredientRequirement] = []

        for entry in meal_plan.entries:

            recipe = entry.recipe

            for recipe_ingredient in recipe.recipe_ingredients:

                requirements.append(
                    IngredientRequirement(
                        ingredient_id=recipe_ingredient.ingredient_id,
                        quantity=recipe_ingredient.quantity,
                        unit=recipe_ingredient.unit,
                        recipe_servings=recipe.servings,
                        planned_servings=entry.servings,
                    )
                )

        return requirements


    def _extract_pantry_inventory(
        self,
        user_id: int,
    ) -> list[PantryInventory]:

        pantry_items = (
            self.pantry_item_repository.get_by_user_id(user_id)
        )

        return [
            PantryInventory(
                ingredient_id=item.ingredient_id,
                quantity=item.quantity,
                unit=item.unit,
                expiration_date=item.expiration_date,
            )
            for item in pantry_items
        ]


    def _prepare_quantity_for_persistence(
        self,
        quantity: Decimal,
    ) -> Decimal:

        if not quantity.is_finite() or quantity <= 0:
            raise ValueError(
                "Quantity must be finite and greater than zero"
            )

        maximum_quantity = Decimal("99999999.99")

        if quantity > maximum_quantity:
            raise ValueError(
                "Quantity exceeds maximum supported value"
            )

        rounded_quantity = quantity.quantize(
            Decimal("0.01"),
            rounding=ROUND_UP,
        )

        return rounded_quantity


    def generate_grocery_list(
        self,
        user_id: int,
        generation_data: GroceryListGenerateRequest,
    ) -> GroceryList:

        try:
            # 1. Validate user.
            user = self.user_repository.get_by_id(user_id)

            if user is None:
                raise UserNotFoundError("User does not exist")

            # 2. Validate meal plan ownership.
            meal_plan = self.meal_plan_repository.get_by_id(
                generation_data.meal_plan_id,
                user_id,
            )

            if meal_plan is None:
                raise MealPlanNotFoundError(
                    "Meal plan does not exist or does not belong to this user"
                )

            # 3. Extract ingredient requirements.
            requirements = self._extract_ingredient_requirements(
                meal_plan
            )

            if not requirements:
                raise ValueError(
                    "Meal plan does not contain ingredient requirements"
                )

            # 4. Aggregate ingredient quantities.
            aggregated_ingredients = aggregate_ingredients(
                requirements
            )

            # 5. Optionally deduct pantry inventory.
            if generation_data.deduct_pantry_inventory:

                inventory = self._extract_pantry_inventory(
                    user_id
                )

                aggregated_ingredients = deduct_pantry_inventory(
                    requirements=aggregated_ingredients,
                    inventory=inventory,
                    reference_date=max(
                        date.today(),
                        meal_plan.end_date,
                    ),
                )

            # 6. Prepare quantities for persistence.
            prepared_items = [
                (
                    ingredient.ingredient_id,
                    self._prepare_quantity_for_persistence(
                        ingredient.quantity
                    ),
                    ingredient.unit,
                )
                for ingredient in aggregated_ingredients
            ]

            # 7. Create grocery list.
            grocery_list = GroceryList(
                user_id=user_id,
                meal_plan_id=meal_plan.id,
                name=generation_data.name,
            )

            grocery_list = (
                self.grocery_list_repository.create(
                    grocery_list
                )
            )

            grocery_list_id = grocery_list.id

            # 8. Create grocery list items.
            for ingredient_id, quantity, unit in prepared_items:

                grocery_list_item = GroceryListItem(
                    grocery_list_id=grocery_list_id,
                    ingredient_id=ingredient_id,
                    quantity=quantity,
                    unit=unit,
                )

                self.grocery_list_item_repository.create(
                    grocery_list_item
                )

            # 9. Retrieve complete relationship graph.
            created_grocery_list = (
                self.grocery_list_repository.get_by_id(
                    grocery_list_id,
                    user_id,
                )
            )

            if created_grocery_list is None:
                raise RuntimeError(
                    "Failed to retrieve generated grocery list"
                )

            # 10. Commit the transaction.
            self.db.commit()

            return created_grocery_list

        except Exception:
            self.db.rollback()
            raise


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


    