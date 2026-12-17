from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.session import get_db
from backend.schemas.pantry_item import (
    PantryItemCreate,
    PantryItemResponse,
    PantryItemUpdate,
)
from backend.services.pantry_item import (
    IngredientNotFoundError,
    PantryItemNotFoundError,
    PantryItemService,
    UserNotFoundError,
)

router = APIRouter(
    prefix="/api/v1/pantry-items",
    tags=["Pantry Items"],
)


def get_pantry_item_service(
    db: Session = Depends(get_db),
) -> PantryItemService:
    return PantryItemService(db)


@router.post(
    "/",
    response_model=PantryItemResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_pantry_item(
    pantry_item_data: PantryItemCreate,
    service: PantryItemService = Depends(get_pantry_item_service),
):
    try:
        return service.create_pantry_item(pantry_item_data)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except IngredientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=list[PantryItemResponse],
)
def get_pantry_items(
    user_id: int,
    service: PantryItemService = Depends(get_pantry_item_service),
):
    try:
        return service.get_pantry_items(user_id)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{pantry_item_id}",
    response_model=PantryItemResponse,
)
def get_pantry_item(
    pantry_item_id: int,
    user_id: int,
    service: PantryItemService = Depends(get_pantry_item_service),
):
    try:
        return service.get_pantry_item_by_id(
            pantry_item_id,
            user_id,
        )

    except PantryItemNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{pantry_item_id}",
    response_model=PantryItemResponse,
)
def update_pantry_item(
    pantry_item_id: int,
    user_id: int,
    update_data: PantryItemUpdate,
    service: PantryItemService = Depends(get_pantry_item_service),
):
    try:
        return service.update_pantry_item(
            pantry_item_id,
            user_id,
            update_data,
        )

    except PantryItemNotFoundError as exc:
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
    "/{pantry_item_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_pantry_item(
    pantry_item_id: int,
    user_id: int,
    service: PantryItemService = Depends(get_pantry_item_service),
):
    try:
        service.delete_pantry_item(pantry_item_id, user_id)

    except PantryItemNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
