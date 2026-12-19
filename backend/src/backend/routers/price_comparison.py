from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)

from backend.dependencies.retailers import (
    get_price_comparison_service,
)

from backend.integrations.retailers.base import (
    RetailerProviderError,
)

from backend.integrations.retailers.auth import (
    KrogerAuthenticationError,
)

from backend.schemas.price_comparison import (
    ProductComparisonResponse,
)

from backend.services.price_comparison import (
    PriceComparisonService,
    ProductComparisonResult,
)


router = APIRouter(
    prefix="/api/v1/price-comparisons",
    tags=["Price Comparisons"],
)


@router.get(
    "",
    response_model=ProductComparisonResponse,
    status_code=status.HTTP_200_OK,
)
def compare_product_prices(
    product_id: Annotated[
        str,
        Query(
            min_length=1,
            max_length=32,
            pattern=r"^[0-9]+$",
        ),
    ],
    postal_code: Annotated[
        str,
        Query(pattern=r"^[0-9]{5}$"),
    ],
    target_unit: Annotated[
        str,
        Query(min_length=1, max_length=30),
    ],
    service: Annotated[
        PriceComparisonService,
        Depends(get_price_comparison_service),
    ],
    radius_miles: Annotated[
        int,
        Query(ge=1, le=50),
    ] = 10,
    limit: Annotated[
        int,
        Query(ge=1, le=10),
    ] = 5,
    currency: Annotated[
        str,
        Query(pattern=r"^[a-zA-Z]{3}$"),
    ] = "USD",
    allow_promotional: bool = True,
    allow_unknown_stock: bool = True,
) -> ProductComparisonResult:

    try:
        return service.compare_product(
            product_id=product_id,
            postal_code=postal_code,
            target_unit=target_unit,
            radius_miles=radius_miles,
            limit=limit,
            currency=currency,
            allow_promotional=allow_promotional,
            allow_unknown_stock=allow_unknown_stock,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except KrogerAuthenticationError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Retailer authentication failed",
        ) from None

    except RetailerProviderError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Retailer service request failed",
        ) from None