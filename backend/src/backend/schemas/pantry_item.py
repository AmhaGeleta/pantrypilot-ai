
from datetime import date, datetime
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.schemas.ingredient import IngredientResponse


class PantryItemCreate(BaseModel):
    user_id: int
    ingredient_id: int
    quantity: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2,
    )
    unit: str = Field(min_length=1, max_length=30)
    expiration_date: date | None = None


class PantryItemUpdate(BaseModel):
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
    expiration_date: date | None = None

    @field_validator("quantity", "unit", mode="before")
    @classmethod
    def reject_null_values(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")
        return value


class PantryItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    ingredient_id: int
    quantity: Decimal
    unit: str
    expiration_date: date | None
    ingredient: IngredientResponse
    created_at: datetime
