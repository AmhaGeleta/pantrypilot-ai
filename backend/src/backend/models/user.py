
from datetime import datetime

from sqlalchemy import DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )

    full_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    pantry_items: Mapped[list["PantryItem"]] = relationship(
        back_populates="user",
    )

    recipes: Mapped[list["Recipe"]] = relationship(
        back_populates="user",
    )

    meal_plans: Mapped[list["MealPlan"]] = relationship(
        back_populates="user",
    )

    grocery_lists: Mapped[list["GroceryList"]] = relationship(
        back_populates="user",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
