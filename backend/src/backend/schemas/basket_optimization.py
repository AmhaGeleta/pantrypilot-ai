from typing import Annotated

from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from backend.schemas.price_comparison import (
    UnitPriceResponse,
    RetailerOfferResponse,
    RetailerLocationResponse,
)

class IngredientProductMappingRequest(BaseModel):

    ingredient_id: int = Field(gt=0)

    retailer: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            to_lower=True,
            min_length=1,
        ),
    ]

    product_id: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
        ),
    ]


class BasketOptimizationRequest(BaseModel):

    postal_code: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            pattern=r"^[0-9]{5}$",
        ),
    ]

    latitude: float = Field(
        ge=-90,
        le=90,
        allow_inf_nan=False,
    )

    longitude: float = Field(
        ge=-180,
        le=180,
        allow_inf_nan=False,
    )

    cost_per_mile: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
    )

    radius_miles: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    limit_per_retailer: int = Field(
        default=5,
        ge=1,
        le=10,
    )

    max_locations: int = Field(
        default=10,
        ge=1,
        le=10,
    )

    max_stores: int = Field(
        default=2,
        ge=1,
        le=3,
    )

    currency: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            to_upper=True,
            pattern=r"^[A-Za-z]{3}$",
        ),
    ] = "USD"

    allow_promotional: bool = True

    allow_unknown_stock: bool = True

    product_mappings: list[
        IngredientProductMappingRequest
    ] = Field(
        default_factory=list,
        max_length=100,
    )


class BasketRequirementResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    ingredient_id: int
    quantity: Decimal
    unit: str


class PackagePurchaseResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    required_quantity: Decimal
    package_count: int
    purchased_quantity: Decimal
    surplus_quantity: Decimal
    total_cost: Decimal
    unit_price: UnitPriceResponse


class BasketItemPurchaseResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    requirement: BasketRequirementResponse
    offer: RetailerOfferResponse
    purchase: PackagePurchaseResponse


class UnfulfilledBasketItemResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    requirement: BasketRequirementResponse
    reason: str


class StoreBasketResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    location: RetailerLocationResponse
    currency: str

    purchases: list[BasketItemPurchaseResponse]
    unfulfilled_items: list[UnfulfilledBasketItemResponse]

    subtotal: Decimal
    total_cost: Decimal | None
    is_complete: bool


class MultiStoreBasketPlanResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    locations: list[RetailerLocationResponse]

    purchases: list[BasketItemPurchaseResponse]

    currency: str

    total_cost: Decimal
    store_count: int


class GeoPointResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    latitude: float
    longitude: float


class ShoppingRouteResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    origin: GeoPointResponse

    locations: list[RetailerLocationResponse]

    total_distance_miles: Decimal


class TravelCostEstimateResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    distance_miles: Decimal
    cost_per_mile: Decimal
    currency: str
    total_cost: Decimal


class CombinedShoppingPlanResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    basket_plan: MultiStoreBasketPlanResponse

    route: ShoppingRouteResponse

    travel_estimate: TravelCostEstimateResponse

    grocery_cost: Decimal
    travel_cost: Decimal
    total_cost: Decimal


class ExcludedShoppingPlanResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    basket_plan: MultiStoreBasketPlanResponse
    reason: str


class MultiStoreOptimizationResultResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    requirements: list[BasketRequirementResponse]

    store_results: list[StoreBasketResponse]

    plans: list[MultiStoreBasketPlanResponse]

    unavailable_requirements: list[
        BasketRequirementResponse
    ]

    currency: str

    best_plan: MultiStoreBasketPlanResponse | None

    is_complete: bool


class CombinedOptimizationResultResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    basket_result: MultiStoreOptimizationResultResponse

    ranked_plans: list[CombinedShoppingPlanResponse]

    excluded_plans: list[ExcludedShoppingPlanResponse]

    best_plan: CombinedShoppingPlanResponse | None

    is_complete: bool


class RetailerDiscoveryResultResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    retailer: str

    locations: list[RetailerLocationResponse]

    failure_reason: str | None = None


class ProductOfferRetrievalFailureResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    product_id: str
    reason: str


class StoreOfferRetrievalResultResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    location: RetailerLocationResponse

    offers: list[RetailerOfferResponse]

    retrieval_failures: list[
        ProductOfferRetrievalFailureResponse
    ]

    products_without_offers: list[str]


class BasketOptimizationResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    discovery_results: list[
        RetailerDiscoveryResultResponse
    ]

    candidate_locations: list[
        RetailerLocationResponse
    ]

    offer_results: list[
        StoreOfferRetrievalResultResponse
    ]

    optimization: CombinedOptimizationResultResponse