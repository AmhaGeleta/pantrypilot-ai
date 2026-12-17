
from sqlalchemy.orm import Session

from backend.models.meal_plan import MealPlan
from backend.models.meal_plan_entry import MealPlanEntry

from backend.repositories.meal_plan import MealPlanRepository
from backend.repositories.meal_plan_entry import MealPlanEntryRepository
from backend.repositories.recipe import RecipeRepository
from backend.repositories.user import UserRepository

from backend.schemas.meal_plan import (
    MealPlanCreate,
    MealPlanUpdate,
    MealPlanEntryCreate,
    MealPlanEntryUpdate,
)

from backend.services.recipe import (
    UserNotFoundError,
    RecipeNotFoundError,
)


class MealPlanNotFoundError(Exception):
    pass


class MealPlanEntryNotFoundError(Exception):
    pass


class MealPlanDateError(Exception):
    pass


class MealPlanService:
    def __init__(self, db: Session):
        self.meal_plan_repository = MealPlanRepository(db)
        self.meal_plan_entry_repository = MealPlanEntryRepository(db)
        self.recipe_repository = RecipeRepository(db)
        self.user_repository = UserRepository(db)
        self.db = db

    def create_meal_plan(
        self,
        meal_plan_data: MealPlanCreate,
    ) -> MealPlan:
        try:
            user = self.user_repository.get_by_id(
                meal_plan_data.user_id
            )

            if user is None:
                raise UserNotFoundError("User does not exist")

            meal_plan = MealPlan(
                user_id=meal_plan_data.user_id,
                name=meal_plan_data.name,
                start_date=meal_plan_data.start_date,
                end_date=meal_plan_data.end_date,
            )

            meal_plan = self.meal_plan_repository.create(meal_plan)
            meal_plan_id = meal_plan.id

            self.db.commit()

            created_meal_plan = self.meal_plan_repository.get_by_id(
                meal_plan_id,
                meal_plan_data.user_id,
            )

            if created_meal_plan is None:
                raise RuntimeError(
                    "Created meal plan could not be retrieved"
                )

            return created_meal_plan

        except Exception:
            self.db.rollback()
            raise

    def get_meal_plans(self, user_id: int) -> list[MealPlan]:
        user = self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User does not exist")

        return self.meal_plan_repository.get_by_user_id(user_id)

    def get_meal_plan_by_id(
        self,
        meal_plan_id: int,
        user_id: int,
    ) -> MealPlan:
        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError("Meal plan does not exist")

        return meal_plan


    def update_meal_plan(
        self,
        meal_plan_id: int,
        user_id: int,
        update_data: MealPlanUpdate,
    ) -> MealPlan:

        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError("Meal plan does not exist")

        update_values = update_data.model_dump(exclude_unset=True)

        if not update_values:
            raise ValueError("At least one field must be provided")

        new_start_date = update_values.get(
            "start_date",
            meal_plan.start_date,
        )

        new_end_date = update_values.get(
            "end_date",
            meal_plan.end_date,
        )

        if new_end_date < new_start_date:
            raise MealPlanDateError(
                "End date cannot precede start date"
            )

        # Ensure existing entries remain within the new date range.
        for entry in meal_plan.entries:
            if not (
                new_start_date
                <= entry.scheduled_date
                <= new_end_date
            ):
                raise MealPlanDateError(
                    "Updated date range would exclude an existing meal plan entry"
                )

        try:
            self.meal_plan_repository.update(
                meal_plan,
                update_values,
            )

            self.db.commit()

            updated_meal_plan = self.meal_plan_repository.get_by_id(
                meal_plan_id,
                user_id,
            )

            if updated_meal_plan is None:
                raise RuntimeError(
                    "Updated meal plan could not be retrieved"
                )

            return updated_meal_plan

        except Exception:
            self.db.rollback()
            raise


    def add_meal_plan_entry(
        self,
        meal_plan_id: int,
        user_id: int,
        entry_data: MealPlanEntryCreate,
    ) -> MealPlan:

        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError("Meal plan does not exist")

        if not (
            meal_plan.start_date
            <= entry_data.scheduled_date
            <= meal_plan.end_date
        ):
            raise MealPlanDateError(
                "Scheduled date must fall within the meal plan date range"
            )

        recipe = self.recipe_repository.get_by_id(
            entry_data.recipe_id,
            user_id,
        )

        if recipe is None:
            raise RecipeNotFoundError(
                "Recipe does not exist or does not belong to this user"
            )

        try:
            entry = MealPlanEntry(
                meal_plan_id=meal_plan_id,
                recipe_id=entry_data.recipe_id,
                scheduled_date=entry_data.scheduled_date,
                meal_type=entry_data.meal_type,
                servings=entry_data.servings,
            )

            self.meal_plan_entry_repository.create(entry)

            self.db.commit()

            updated_meal_plan = self.meal_plan_repository.get_by_id(
                meal_plan_id,
                user_id,
            )

            if updated_meal_plan is None:
                raise RuntimeError(
                    "Meal plan could not be retrieved after adding entry"
                )

            return updated_meal_plan

        except Exception:
            self.db.rollback()
            raise


    def get_meal_plan_entries(
        self,
        meal_plan_id: int,
        user_id: int,
    ) -> list[MealPlanEntry]:

        # First, verify that the meal plan exists
        # and belongs to the requested user.
        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError(
                "Meal plan does not exist"
            )

        # Retrieve all entries belonging to this meal plan.
        return self.meal_plan_entry_repository.get_by_meal_plan_id(
            meal_plan_id
        )


    def update_meal_plan_entry(
        self,
        meal_plan_id: int,
        entry_id: int,
        user_id: int,
        update_data: MealPlanEntryUpdate,
    ) -> MealPlan:

        # Verify that the meal plan belongs to the user.
        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError(
                "Meal plan does not exist"
            )

        # Retrieve the entry within the specified meal plan.
        entry = self.meal_plan_entry_repository.get_by_id(
            entry_id,
            meal_plan_id,
        )

        if entry is None:
            raise MealPlanEntryNotFoundError(
                "Meal plan entry does not exist"
            )

        update_values = update_data.model_dump(
            exclude_unset=True
        )

        if not update_values:
            raise ValueError(
                "At least one field must be provided"
            )

        # Validate the final scheduled date.
        new_scheduled_date = update_values.get(
            "scheduled_date",
            entry.scheduled_date,
        )

        if not (
            meal_plan.start_date
            <= new_scheduled_date
            <= meal_plan.end_date
        ):
            raise MealPlanDateError(
                "Scheduled date must fall within the meal plan date range"
            )

        # Validate recipe ownership if the recipe is being changed.
        if "recipe_id" in update_values:
            recipe = self.recipe_repository.get_by_id(
                update_values["recipe_id"],
                user_id,
            )

            if recipe is None:
                raise RecipeNotFoundError(
                    "Recipe does not exist or does not belong to this user"
                )

        try:
            self.meal_plan_entry_repository.update(
                entry,
                update_values,
            )

            self.db.commit()

            updated_meal_plan = self.meal_plan_repository.get_by_id(
                meal_plan_id,
                user_id,
            )

            if updated_meal_plan is None:
                raise RuntimeError(
                    "Meal plan could not be retrieved after updating entry"
                )

            return updated_meal_plan

        except Exception:
            self.db.rollback()
            raise


    def delete_meal_plan_entry(
        self,
        meal_plan_id: int,
        entry_id: int,
        user_id: int,
    ) -> MealPlan:

        # Verify parent plan ownership.
        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError(
                "Meal plan does not exist"
            )

        # Retrieve the entry within the specified plan.
        entry = self.meal_plan_entry_repository.get_by_id(
            entry_id,
            meal_plan_id,
        )

        if entry is None:
            raise MealPlanEntryNotFoundError(
                "Meal plan entry does not exist"
            )

        try:
            self.meal_plan_entry_repository.delete(entry)

            self.db.commit()

            updated_meal_plan = self.meal_plan_repository.get_by_id(
                meal_plan_id,
                user_id,
            )

            if updated_meal_plan is None:
                raise RuntimeError(
                    "Meal plan could not be retrieved after deleting entry"
                )

            return updated_meal_plan

        except Exception:
            self.db.rollback()
            raise


    def delete_meal_plan(
        self,
        meal_plan_id: int,
        user_id: int,
    ) -> None:
        meal_plan = self.meal_plan_repository.get_by_id(
            meal_plan_id,
            user_id,
        )

        if meal_plan is None:
            raise MealPlanNotFoundError("Meal plan does not exist")

        try:
            self.meal_plan_repository.delete(meal_plan)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise