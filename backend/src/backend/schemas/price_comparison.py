from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from backend.domain.effective_price_calculator import PriceSource


class RetailerLocationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    retailer: str
    location_id: str
    name: str
    postal_code: str

    address: str | None
    city: str | None
    state: str | None

    latitude: float | None
    longitude: float | None


class RetailerProductResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    retailer: str
    product_id: str
    name: str

    upc: str | None
    brand: str | None
    package_size: str | None


class RetailerOfferResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    product: RetailerProductResponse
    location: RetailerLocationResponse

    regular_price: Decimal | None
    promotional_price: Decimal | None

    currency: str
    in_stock: bool | None
    item_id: str | None

    observed_at: datetime


class EffectivePriceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    amount: Decimal
    source: PriceSource


class UnitPriceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    amount: Decimal
    unit: str
    normalized_quantity: Decimal

    effective_price: EffectivePriceResponse


class ComparedOfferResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    offer: RetailerOfferResponse
    unit_price: UnitPriceResponse


class ExcludedOfferResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    offer: RetailerOfferResponse
    reason: str


class PriceComparisonResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    target_unit: str
    currency: str

    ranked_offers: list[ComparedOfferResponse]
    excluded_offers: list[ExcludedOfferResponse]


class OfferRetrievalFailureResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    location: RetailerLocationResponse
    reason: str


class ProductComparisonResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    product_id: str

    locations: list[RetailerLocationResponse]

    comparison: PriceComparisonResponse

    retrieval_failures: list[OfferRetrievalFailureResponse]

    locations_without_offers: list[RetailerLocationResponse]