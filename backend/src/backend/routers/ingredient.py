from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.session import get_db
from backend.schemas.ingredient import IngredientCreate, IngredientResponse
from backend.services.ingredient import (
    DuplicateIngredientError,
    IngredientService,
)

router = APIRouter(
    prefix="/api/v1/ingredients",
    tags=["Ingredients"],
)


def get_ingredient_service(
    db: Session = Depends(get_db),
) -> IngredientService:
    return IngredientService(db)


@router.post(
    "/",
    response_model=IngredientResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_ingredient(
    ingredient_data: IngredientCreate,
    service: IngredientService = Depends(get_ingredient_service),
):
    try:
        return service.create_ingredient(ingredient_data)

    except DuplicateIngredientError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=list[IngredientResponse],
)
def get_ingredients(
    service: IngredientService = Depends(get_ingredient_service),
):
    return service.get_ingredients()


@router.get(
    "/{ingredient_id}",
    response_model=IngredientResponse,
)
def get_ingredient(
    ingredient_id: int,
    service: IngredientService = Depends(get_ingredient_service),
):
    ingredient = service.get_ingredient_by_id(ingredient_id)

    if ingredient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ingredient not found",
        )

    return ingredient