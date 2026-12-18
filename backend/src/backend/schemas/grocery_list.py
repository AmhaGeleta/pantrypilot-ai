
from datetime import datetime
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.schemas.ingredient import IngredientResponse


class GroceryListItemCreate(BaseModel):
    ingredient_id: int = Field(gt=0)

    quantity: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2,
    )

    unit: str = Field(
        min_length=1,
        max_length=30,
    )

    @field_validator("unit")
    @classmethod
    def validate_unit(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Unit cannot be blank")

        return value


class GroceryListItemUpdate(BaseModel):
    ingredient_id: int | None = Field(
        default=None,
        gt=0,
    )

    quantity: Decimal | None = Field(
        default=None,
        gt=0,
        max_digits=10,
        decimal_places=2,
    )

    unit: str | None = Field(
        default=None,
        min_length=1,
        max_length=30,
    )

    @field_validator("unit")
    @classmethod
    def validate_unit(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Unit cannot be blank")

        return value

    @field_validator(
        "ingredient_id",
        "quantity",
        "unit",
        mode="before",
    )
    @classmethod
    def reject_null_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")

        return value


class GroceryListItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    grocery_list_id: int
    ingredient_id: int
    quantity: Decimal
    unit: str

    ingredient: IngredientResponse


class GroceryListCreate(BaseModel):
    user_id: int = Field(gt=0)
    meal_plan_id: int | None = Field(
        default=None,
        gt=0,
    )

    name: str = Field(
        min_length=1,
        max_length=150,
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Grocery list name cannot be blank")

        return value


class GroceryListUpdate(BaseModel):
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=150,
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Grocery list name cannot be blank")

        return value

    @field_validator("name", mode="before")
    @classmethod
    def reject_null_name(cls, value):
        if value is None:
            raise ValueError("Name cannot be null")

        return value


class GroceryListResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    meal_plan_id: int | None
    name: str
    created_at: datetime

    items: list[GroceryListItemResponse]


class GroceryListGenerateRequest(BaseModel):
    meal_plan_id: int = Field(gt=0)

    name: str = Field(
        min_length=1,
        max_length=150,
    )

    deduct_pantry_inventory: bool = True

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Grocery list name cannot be blank")

        return value