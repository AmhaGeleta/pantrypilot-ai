from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.session import get_db

from backend.services.grocery_list import (
    GroceryListService,
    UserNotFoundError,
    MealPlanNotFoundError,
    GroceryListNotFoundError,
    GroceryListItemNotFoundError,
)

from backend.services.recipe import IngredientNotFoundError

from backend.schemas.grocery_list import (
    GroceryListCreate,
    GroceryListUpdate,
    GroceryListResponse,
    GroceryListItemCreate,
    GroceryListItemUpdate,
    GroceryListGenerateRequest
)


router = APIRouter(
    prefix="/api/v1/grocery-lists",
    tags=["Grocery Lists"],
)


def get_grocery_list_service(
    db: Session = Depends(get_db),
) -> GroceryListService:
    return GroceryListService(db)


@router.post(
    "/",
    response_model=GroceryListResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_grocery_list(
    grocery_list_data: GroceryListCreate,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.create_grocery_list(
            grocery_list_data
        )

    except (UserNotFoundError, MealPlanNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=list[GroceryListResponse],
)
def get_grocery_lists(
    user_id: int,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.get_grocery_lists(user_id)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{grocery_list_id}",
    response_model=GroceryListResponse,
)
def get_grocery_list_by_id(
    grocery_list_id: int,
    user_id: int,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.get_grocery_list_by_id(
            grocery_list_id,
            user_id,
        )

    except GroceryListNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{grocery_list_id}",
    response_model=GroceryListResponse,
)
def update_grocery_list(
    grocery_list_id: int,
    user_id: int,
    grocery_list_data: GroceryListUpdate,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.update_grocery_list(
            grocery_list_id,
            user_id,
            grocery_list_data,
        )

    except GroceryListNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{grocery_list_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_grocery_list(
    grocery_list_id: int,
    user_id: int,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
) -> None:

    try:
        service.delete_grocery_list(
            grocery_list_id,
            user_id,
        )

    except GroceryListNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/{grocery_list_id}/items",
    response_model=GroceryListResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_grocery_list_item(
    grocery_list_id: int,
    user_id: int,
    item_data: GroceryListItemCreate,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.add_grocery_list_item(
            grocery_list_id,
            user_id,
            item_data,
        )

    except (
        GroceryListNotFoundError,
        IngredientNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{grocery_list_id}/items/{item_id}",
    response_model=GroceryListResponse,
)
def update_grocery_list_item(
    grocery_list_id: int,
    item_id: int,
    user_id: int,
    item_data: GroceryListItemUpdate,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.update_grocery_list_item(
            grocery_list_id,
            item_id,
            user_id,
            item_data,
        )

    except (
        GroceryListNotFoundError,
        GroceryListItemNotFoundError,
        IngredientNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{grocery_list_id}/items/{item_id}",
    response_model=GroceryListResponse,
    status_code=status.HTTP_200_OK,
)
def delete_grocery_list_item(
    grocery_list_id: int,
    item_id: int,
    user_id: int,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.delete_grocery_list_item(
            grocery_list_id,
            item_id,
            user_id,
        )

    except (
        GroceryListNotFoundError,
        GroceryListItemNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/generate",
    response_model=GroceryListResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_grocery_list(
    user_id: int,
    generation_data: GroceryListGenerateRequest,
    service: GroceryListService = Depends(
        get_grocery_list_service
    ),
):
    try:
        return service.generate_grocery_list(
            user_id=user_id,
            generation_data=generation_data,
        )

    except (UserNotFoundError, MealPlanNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
