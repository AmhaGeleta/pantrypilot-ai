from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, Text, func, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


class Recipe(Base):
    __tablename__ = "recipes"

    __table_args__ = (
        CheckConstraint(
            "source IN ('user', 'ai')",
            name="ck_recipe_valid_source",
        ),
        CheckConstraint(
            "prep_time_minutes >= 0",
            name="ck_recipe_prep_time_nonnegative",
        ),
        CheckConstraint(
            "cook_time_minutes >= 0",
            name="ck_recipe_cook_time_nonnegative",
        ),
        CheckConstraint(
            "servings >= 1",
            name="ck_recipe_servings_positive",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True,
    )

    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="user",
        server_default="user",
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    instructions: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
    )

    prep_time_minutes: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    cook_time_minutes: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    servings: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    user: Mapped["User"] = relationship(
        back_populates="recipes",
    )
    
    recipe_ingredients: Mapped[list["RecipeIngredient"]] = relationship(
        back_populates="recipe",
        cascade="all, delete-orphan",
    )

    meal_plan_entries: Mapped[list["MealPlanEntry"]] = relationship(
        back_populates="recipe",
    )