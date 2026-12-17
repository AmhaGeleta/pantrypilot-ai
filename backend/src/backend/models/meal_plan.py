
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


class MealPlan(Base):
    __tablename__ = "meal_plans"

    __table_args__ = (
        CheckConstraint(
            "end_date >= start_date",
            name="ck_meal_plan_valid_date_range",
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True,
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    start_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    end_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    user: Mapped["User"] = relationship(
        back_populates="meal_plans",
    )

    entries: Mapped[list["MealPlanEntry"]] = relationship(
        back_populates="meal_plan",
        cascade="all, delete-orphan",
    )

    grocery_lists: Mapped[list["GroceryList"]] = relationship(
        back_populates="meal_plan",
    )
