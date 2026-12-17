from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.session import get_db

from backend.schemas.recipe import (
    RecipeCreate,
    RecipeUpdate,
    RecipeIngredientsUpdate,
    RecipeResponse,
)

from backend.services.recipe import (
    RecipeService,
    UserNotFoundError,
    IngredientNotFoundError,
    RecipeNotFoundError,
    RecipeInUseError,
)


router = APIRouter(
    prefix="/api/v1/recipes",
    tags=["Recipes"],
)


def get_recipe_service(
    db: Session = Depends(get_db),
) -> RecipeService:
    return RecipeService(db)


@router.post(
    "/",
    response_model=RecipeResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_recipe(
    recipe_data: RecipeCreate,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        return recipe_service.create_recipe(recipe_data)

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
    response_model=list[RecipeResponse],
)
def get_recipes(
    user_id: int,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        return recipe_service.get_recipes(user_id)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{recipe_id}",
    response_model=RecipeResponse,
)
def get_recipe_by_id(
    recipe_id: int,
    user_id: int,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        return recipe_service.get_recipe_by_id(recipe_id, user_id)

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{recipe_id}",
    response_model=RecipeResponse,
)
def update_recipe(
    recipe_id: int,
    user_id: int,
    recipe_data: RecipeUpdate,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        return recipe_service.update_recipe(
            recipe_id,
            user_id,
            recipe_data,
        )

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.put(
    "/{recipe_id}/ingredients",
    response_model=RecipeResponse,
)
def replace_recipe_ingredients(
    recipe_id: int,
    user_id: int,
    ingredient_data: RecipeIngredientsUpdate,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        return recipe_service.replace_recipe_ingredients(
            recipe_id,
            user_id,
            ingredient_data,
        )

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except IngredientNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{recipe_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_recipe(
    recipe_id: int,
    user_id: int,
    recipe_service: RecipeService = Depends(get_recipe_service),
):
    try:
        recipe_service.delete_recipe(recipe_id, user_id)

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RecipeInUseError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc