from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.database.session import get_db
from backend.schemas.meal_plan import (
    MealPlanCreate,
    MealPlanUpdate,
    MealPlanResponse,
    MealPlanEntryCreate,
    MealPlanEntryUpdate,
    MealPlanEntryResponse,
)
from backend.services.meal_plan import (
    MealPlanService,
    MealPlanNotFoundError,
    MealPlanEntryNotFoundError,
    MealPlanDateError,
)
from backend.services.recipe import (
    UserNotFoundError,
    RecipeNotFoundError,
)


router = APIRouter(
    prefix="/api/v1/meal-plans",
    tags=["Meal Plans"],
)


def get_meal_plan_service(
    db: Session = Depends(get_db),
) -> MealPlanService:
    return MealPlanService(db)


@router.post(
    "/",
    response_model=MealPlanResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_meal_plan(
    meal_plan_data: MealPlanCreate,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.create_meal_plan(meal_plan_data)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=list[MealPlanResponse],
)
def get_meal_plans(
    user_id: int,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.get_meal_plans(user_id)

    except UserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{meal_plan_id}",
    response_model=MealPlanResponse,
)
def get_meal_plan_by_id(
    meal_plan_id: int,
    user_id: int,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.get_meal_plan_by_id(
            meal_plan_id,
            user_id,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{meal_plan_id}",
    response_model=MealPlanResponse,
)
def update_meal_plan(
    meal_plan_id: int,
    user_id: int,
    update_data: MealPlanUpdate,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.update_meal_plan(
            meal_plan_id,
            user_id,
            update_data,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except MealPlanDateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{meal_plan_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_meal_plan(
    meal_plan_id: int,
    user_id: int,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        service.delete_meal_plan(
            meal_plan_id,
            user_id,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/{meal_plan_id}/entries",
    response_model=MealPlanResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_meal_plan_entry(
    meal_plan_id: int,
    user_id: int,
    entry_data: MealPlanEntryCreate,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.add_meal_plan_entry(
            meal_plan_id,
            user_id,
            entry_data,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except MealPlanDateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get(
    "/{meal_plan_id}/entries",
    response_model=list[MealPlanEntryResponse],
)
def get_meal_plan_entries(
    meal_plan_id: int,
    user_id: int,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.get_meal_plan_entries(
            meal_plan_id,
            user_id,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{meal_plan_id}/entries/{entry_id}",
    response_model=MealPlanResponse,
)
def update_meal_plan_entry(
    meal_plan_id: int,
    entry_id: int,
    user_id: int,
    update_data: MealPlanEntryUpdate,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        return service.update_meal_plan_entry(
            meal_plan_id,
            entry_id,
            user_id,
            update_data,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except MealPlanEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RecipeNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except MealPlanDateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{meal_plan_id}/entries/{entry_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_meal_plan_entry(
    meal_plan_id: int,
    entry_id: int,
    user_id: int,
    service: MealPlanService = Depends(get_meal_plan_service),
):
    try:
        service.delete_meal_plan_entry(
            meal_plan_id,
            entry_id,
            user_id,
        )

    except MealPlanNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except MealPlanEntryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc