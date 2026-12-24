from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    status,
)

from sqlalchemy.orm import Session

from backend.database.session import get_db

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.dependencies.retailers import (
    get_retailer_provider,
)

from backend.dependencies.basket_optimization import (
    build_grocery_list_optimization_service,
)

from backend.schemas.basket_optimization import (
    BasketOptimizationRequest,
    BasketOptimizationResponse,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.services.grocery_list import (
    GroceryListNotFoundError,
)

from backend.integrations.retailers.auth import (
    KrogerAuthenticationError,
)

from backend.integrations.retailers.base import (
    RetailerProviderError,
)

router = APIRouter(
    prefix="/api/v1/grocery-lists",
    tags=["Grocery List Optimization"],
)


@router.post(
    "/{grocery_list_id}/optimize",
    response_model=BasketOptimizationResponse,
    status_code=status.HTTP_200_OK,
)
def optimize_grocery_list(
    grocery_list_id: Annotated[int, Path(gt=0)],
    user_id: Annotated[int, Query(gt=0)],
    payload: BasketOptimizationRequest,
    db: Annotated[Session, Depends(get_db)],
    provider: Annotated[
        RetailerProvider,
        Depends(get_retailer_provider),
    ],
) -> BasketOptimizationResponse:

    try:

        service = build_grocery_list_optimization_service(
            db=db,
            provider=provider,
            product_mappings=payload.product_mappings,
        )

        origin = GeoPoint(
            latitude=payload.latitude,
            longitude=payload.longitude,
        )

        result = service.optimize_grocery_list(
            grocery_list_id=grocery_list_id,
            user_id=user_id,
            postal_code=payload.postal_code,
            origin=origin,
            cost_per_mile=payload.cost_per_mile,
            radius_miles=payload.radius_miles,
            limit_per_retailer=payload.limit_per_retailer,
            max_locations=payload.max_locations,
            max_stores=payload.max_stores,
            currency=payload.currency,
            allow_promotional=payload.allow_promotional,
            allow_unknown_stock=payload.allow_unknown_stock,
        )

    except GroceryListNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Grocery list not found",
        ) from None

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

    return BasketOptimizationResponse.model_validate(
        result
    )