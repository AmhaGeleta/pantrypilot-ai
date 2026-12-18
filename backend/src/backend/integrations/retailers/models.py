from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class RetailerLocation:
    retailer: str
    location_id: str
    name: str
    postal_code: str

    address: str | None = None
    city: str | None = None
    state: str | None = None

    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True, slots=True)
class RetailerProduct:
    retailer: str
    product_id: str
    name: str

    upc: str | None = None
    brand: str | None = None
    package_size: str | None = None


@dataclass(frozen=True, slots=True)
class RetailerOffer:
    product: RetailerProduct
    location: RetailerLocation
    observed_at: datetime

    regular_price: Decimal | None = None
    promotional_price: Decimal | None = None

    currency: str = "USD"
    in_stock: bool | None = None

    item_id: str | None = None