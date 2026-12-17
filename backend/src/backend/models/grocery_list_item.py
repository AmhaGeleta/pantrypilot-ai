
from decimal import Decimal

from sqlalchemy import CheckConstraint, ForeignKey, Numeric, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


class GroceryListItem(Base):
    __tablename__ = "grocery_list_items"

    __table_args__ = (
        CheckConstraint(
            "quantity > 0",
            name="ck_grocery_list_item_positive_quantity",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    grocery_list_id: Mapped[int] = mapped_column(
        ForeignKey("grocery_lists.id"),
        nullable=False,
        index=True,
    )

    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey("ingredients.id"),
        nullable=False,
        index=True,
    )

    quantity: Mapped[Decimal] = mapped_column(
        Numeric(10, 2),
        nullable=False,
    )

    unit: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    grocery_list: Mapped["GroceryList"] = relationship(
        back_populates="items",
    )

    ingredient: Mapped["Ingredient"] = relationship(
        back_populates="grocery_list_items",
    )
