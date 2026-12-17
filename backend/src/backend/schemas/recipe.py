
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.schemas.ingredient import IngredientResponse


class RecipeIngredientCreate(BaseModel):
    ingredient_id: int
    quantity: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2,
    )
    unit: str = Field(
        min_length=1,
        max_length=30,
    )


class RecipeCreate(BaseModel):
    user_id: int
    source: Literal["user", "ai"] = "user"

    title: str = Field(
        min_length=1,
        max_length=200,
    )
    description: str | None = None
    instructions: list[str] = Field(min_length=1)

    prep_time_minutes: int = Field(ge=0)
    cook_time_minutes: int = Field(ge=0)
    servings: int = Field(ge=1)

    ingredients: list[RecipeIngredientCreate] = Field(min_length=1)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Title cannot be blank")
        return value

    @field_validator("instructions")
    @classmethod
    def validate_instructions(cls, value: list[str]) -> list[str]:
        cleaned = [instruction.strip() for instruction in value]

        if any(not instruction for instruction in cleaned):
            raise ValueError("Instructions cannot contain blank steps")

        return cleaned


class RecipeIngredientsUpdate(BaseModel):
    ingredients: list[RecipeIngredientCreate] = Field(min_length=1)


class RecipeUpdate(BaseModel):
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    description: str | None = None
    instructions: list[str] | None = Field(
        default=None,
        min_length=1,
    )
    prep_time_minutes: int | None = Field(
        default=None,
        ge=0,
    )
    cook_time_minutes: int | None = Field(
        default=None,
        ge=0,
    )
    servings: int | None = Field(
        default=None,
        ge=1,
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Title cannot be blank")
        return value

    @field_validator("instructions")
    @classmethod
    def validate_instructions(cls, value: list[str]) -> list[str]:
        cleaned = [instruction.strip() for instruction in value]

        if any(not instruction for instruction in cleaned):
            raise ValueError("Instructions cannot contain blank steps")

        return cleaned

    @field_validator(
        "title",
        "instructions",
        "prep_time_minutes",
        "cook_time_minutes",
        "servings",
        mode="before",
    )
    @classmethod
    def reject_null_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")
        return value


class RecipeIngredientResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ingredient_id: int
    quantity: Decimal
    unit: str
    ingredient: IngredientResponse


class RecipeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    source: Literal["user", "ai"]
    title: str
    description: str | None
    instructions: list[str]
    prep_time_minutes: int
    cook_time_minutes: int
    servings: int
    created_at: datetime

    ingredients: list[RecipeIngredientResponse] = Field(
        validation_alias="recipe_ingredients"
    )
