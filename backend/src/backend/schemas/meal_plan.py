
from datetime import date, datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.schemas.recipe import RecipeResponse


MealType = Literal["breakfast", "lunch", "dinner", "snack"]


class MealPlanCreate(BaseModel):
    user_id: int
    name: str = Field(min_length=1, max_length=150)
    start_date: date
    end_date: date

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Meal plan name cannot be blank")

        return value

    @model_validator(mode="after")
    def validate_date_range(self):
        if self.end_date < self.start_date:
            raise ValueError("End date cannot precede start date")

        return self


class MealPlanUpdate(BaseModel):
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=150,
    )
    start_date: date | None = None
    end_date: date | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Meal plan name cannot be blank")

        return value

    @field_validator("name", "start_date", "end_date", mode="before")
    @classmethod
    def reject_null_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")

        return value

    @model_validator(mode="after")
    def validate_date_range(self):
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.end_date < self.start_date
        ):
            raise ValueError("End date cannot precede start date")

        return self


class MealPlanEntryCreate(BaseModel):
    recipe_id: int
    scheduled_date: date
    meal_type: MealType
    servings: int = Field(ge=1)


class MealPlanEntryUpdate(BaseModel):
    recipe_id: int | None = None
    scheduled_date: date | None = None
    meal_type: MealType | None = None
    servings: int | None = Field(default=None, ge=1)

    @field_validator(
        "recipe_id",
        "scheduled_date",
        "meal_type",
        "servings",
        mode="before",
    )
    @classmethod
    def reject_null_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")

        return value


class MealPlanEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    recipe_id: int
    scheduled_date: date
    meal_type: MealType
    servings: int
    created_at: datetime
    recipe: RecipeResponse


class MealPlanResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    name: str
    start_date: date
    end_date: date
    created_at: datetime
    entries: list[MealPlanEntryResponse]
