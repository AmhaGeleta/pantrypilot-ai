from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class TravelCostEstimate:
    distance_miles: Decimal
    cost_per_mile: Decimal
    currency: str = "USD"

    def __post_init__(self):

        if (
            not self.distance_miles.is_finite()
            or self.distance_miles < 0
        ):
            raise ValueError(
                "Distance must be finite and non-negative"
            )

        if (
            not self.cost_per_mile.is_finite()
            or self.cost_per_mile < 0
        ):
            raise ValueError(
                "Cost per mile must be finite and non-negative"
            )

        currency = self.currency.strip().upper()

        if not currency:
            raise ValueError("Currency cannot be blank")

        object.__setattr__(
            self,
            "currency",
            currency,
        )

    @property
    def total_cost(self) -> Decimal:

        return self.distance_miles * self.cost_per_mile