
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


class MealPlanEntry(Base):
    __tablename__ = "meal_plan_entries"

    __table_args__ = (
        CheckConstraint(
            "servings >= 1",
            name="ck_meal_plan_entry_servings_positive",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True,
    )

    meal_plan_id: Mapped[int] = mapped_column(
        ForeignKey("meal_plans.id"),
        nullable=False,
        index=True,
    )

    recipe_id: Mapped[int] = mapped_column(
        ForeignKey("recipes.id"),
        nullable=False,
        index=True,
    )

    scheduled_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    meal_type: Mapped[str] = mapped_column(
        String(30),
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

    meal_plan: Mapped["MealPlan"] = relationship(
        back_populates="entries",
    )

    recipe: Mapped["Recipe"] = relationship(
        back_populates="meal_plan_entries",
    )
