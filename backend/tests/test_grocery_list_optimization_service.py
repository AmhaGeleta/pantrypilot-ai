from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock, sentinel

import pytest

from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from backend.database.session import Base

from backend.models.user import User
from backend.models.ingredient import Ingredient
from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.grocery_list import (
    GroceryListService,
    GroceryListNotFoundError,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
    BasketOptimizationResult,
)

from backend.services.grocery_list_optimization import (
    GroceryListOptimizationService,
)


# =========================================================
# TEST HELPERS
# =========================================================


def make_item(
    ingredient_id,
    quantity,
    unit,
):

    return GroceryListItem(
        ingredient_id=ingredient_id,
        quantity=Decimal(quantity),
        unit=unit,
    )


def make_grocery_list(
    items=None,
    grocery_list_id=15,
    user_id=1,
):

    grocery_list = GroceryList(
        id=grocery_list_id,
        user_id=user_id,
        name="Test Grocery List",
    )

    grocery_list.items = (
        [] if items is None else items
    )

    return grocery_list


def make_service():

    grocery_list_service = Mock(
        spec=GroceryListService
    )

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    basket_service.optimize.return_value = (
        sentinel.optimization_result
    )

    service = GroceryListOptimizationService(
        grocery_list_service=grocery_list_service,
        basket_optimization_service=basket_service,
    )

    return (
        service,
        grocery_list_service,
        basket_service,
    )


# =========================================================
# FIXTURES
# =========================================================


@pytest.fixture
def origin():

    return GeoPoint(0, 0)


@pytest.fixture
def db_session():

    engine = create_engine(
        "sqlite://",
        connect_args={
            "check_same_thread": False
        },
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as db:

        try:
            yield db

        finally:
            db.rollback()

    engine.dispose()


@pytest.fixture
def database_grocery_list(db_session):

    user = User(
        email="owner@example.com",
        full_name="Grocery List Owner",
    )

    other_user = User(
        email="other@example.com",
        full_name="Another User",
    )

    milk = Ingredient(
        name="Milk",
        category="Dairy",
        default_unit="milliliter",
    )

    db_session.add_all([
        user,
        other_user,
        milk,
    ])

    db_session.flush()

    grocery_list = GroceryList(
        user_id=user.id,
        name="Database Grocery List",
    )

    db_session.add(grocery_list)
    db_session.flush()

    db_session.add_all([
        GroceryListItem(
            grocery_list_id=grocery_list.id,
            ingredient_id=milk.id,
            quantity=Decimal("1"),
            unit="liter",
        ),
        GroceryListItem(
            grocery_list_id=grocery_list.id,
            ingredient_id=milk.id,
            quantity=Decimal("500"),
            unit="milliliter",
        ),
    ])

    db_session.flush()

    return (
        user,
        other_user,
        milk,
        grocery_list,
    )


# =========================================================
# SERVICE INITIALIZATION
# =========================================================


def test_service_dependencies():

    service, grocery_service, basket_service = (
        make_service()
    )

    assert (
        service.grocery_list_service
        is grocery_service
    )

    assert (
        service.basket_optimization_service
        is basket_service
    )


# =========================================================
# INGREDIENT REQUIREMENT EXTRACTION
# =========================================================


def test_extract_single_requirement():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram")
    ])

    requirements = (
        service._extract_ingredient_requirements(
            grocery_list
        )
    )

    assert len(requirements) == 1

    requirement = requirements[0]

    assert requirement.ingredient_id == 1
    assert requirement.quantity == Decimal("500")
    assert requirement.unit == "gram"

    assert requirement.recipe_servings == 1
    assert requirement.planned_servings == 1


def test_extract_multiple_requirements():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(2, "1.5", "liter"),
        make_item(3, "6", "piece"),
    ])

    requirements = (
        service._extract_ingredient_requirements(
            grocery_list
        )
    )

    assert len(requirements) == 3

    assert [
        item.ingredient_id
        for item in requirements
    ] == [1, 2, 3]


def test_extract_empty_grocery_list():

    service, _, _ = make_service()

    grocery_list = make_grocery_list()

    result = service._extract_ingredient_requirements(
        grocery_list
    )

    assert result == []


def test_extract_preserves_duplicate_items():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(1, "1", "kilogram"),
    ])

    result = service._extract_ingredient_requirements(
        grocery_list
    )

    assert len(result) == 2

    assert result[0].quantity == Decimal("500")
    assert result[1].quantity == Decimal("1")

    assert result[0].unit == "gram"
    assert result[1].unit == "kilogram"


def test_extract_does_not_scale_servings():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "750", "gram")
    ])

    result = service._extract_ingredient_requirements(
        grocery_list
    )

    assert result[0].recipe_servings == 1
    assert result[0].planned_servings == 1

    assert result[0].quantity == Decimal("750")


# =========================================================
# BASKET REQUIREMENT BUILDING
# =========================================================


def test_build_single_basket_requirement():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram")
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal("500"),
            "gram",
        )
    ]


def test_build_empty_basket_requirements():

    service, _, _ = make_service()

    grocery_list = make_grocery_list()

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == []


def test_aggregate_duplicate_same_unit():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(1, "750", "gram"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal("1250"),
            "gram",
        )
    ]


def test_aggregate_compatible_mass_units():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(1, "1", "kilogram"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal("1500"),
            "gram",
        )
    ]


def test_aggregate_compatible_volume_units():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "1", "liter"),
        make_item(1, "500", "milliliter"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal("1500"),
            "milliliter",
        )
    ]


def test_aggregate_compatible_count_units():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "1", "dozen"),
        make_item(1, "6", "piece"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal("18"),
            "piece",
        )
    ]


def test_aggregate_different_ingredients():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(1, "1", "kilogram"),
        make_item(2, "1.5", "liter"),
        make_item(3, "6", "piece"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert len(result) == 3

    actual = {
        item.ingredient_id: (
            item.quantity,
            item.unit,
        )
        for item in result
    }

    assert actual == {
        1: (Decimal("1500"), "gram"),
        2: (Decimal("1500"), "milliliter"),
        3: (Decimal("6"), "piece"),
    }


def test_same_units_different_ingredients():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(2, "500", "gram"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert len(result) == 2

    assert {
        item.ingredient_id
        for item in result
    } == {1, 2}


@pytest.mark.parametrize(
    "quantity,unit,expected_quantity,expected_unit",
    [
        ("1", "kg", "1000", "gram"),
        ("1", "g", "1", "gram"),
        ("1", "mg", "0.001", "gram"),
        ("2", "L", "2000", "milliliter"),
        ("500", "ml", "500", "milliliter"),
        ("2", "dozen", "24", "piece"),
        ("6", "pcs", "6", "piece"),
        ("1", "lb", "453.59237", "gram"),
        ("1", "oz", "28.349523125", "gram"),
    ],
)
def test_requirement_unit_conversion(
    quantity,
    unit,
    expected_quantity,
    expected_unit,
):

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, quantity, unit)
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result == [
        BasketRequirement(
            1,
            Decimal(expected_quantity),
            expected_unit,
        )
    ]


def test_requirement_decimal_precision():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "0.1", "kilogram"),
        make_item(1, "0.2", "kilogram"),
    ])

    result = service._build_basket_requirements(
        grocery_list
    )

    assert result[0].quantity == Decimal("300")
    assert result[0].unit == "gram"


@pytest.mark.parametrize(
    "quantity",
    [
        "0",
        "-1",
        "-0.01",
    ],
)
def test_build_invalid_quantity(quantity):

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, quantity, "gram")
    ])

    with pytest.raises(ValueError):

        service._build_basket_requirements(
            grocery_list
        )


@pytest.mark.parametrize(
    "unit",
    [
        "",
        "   ",
        "xyz",
        "pinch",
    ],
)
def test_build_invalid_unit(unit):

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", unit)
    ])

    with pytest.raises(ValueError):

        service._build_basket_requirements(
            grocery_list
        )


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1],
)
def test_build_invalid_ingredient_id(
    ingredient_id,
):

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(
            ingredient_id,
            "500",
            "gram",
        )
    ])

    with pytest.raises(ValueError):

        service._build_basket_requirements(
            grocery_list
        )


def test_build_does_not_modify_original_items():

    service, _, _ = make_service()

    grocery_list = make_grocery_list([
        make_item(1, "500", "gram"),
        make_item(1, "1", "kilogram"),
    ])

    service._build_basket_requirements(
        grocery_list
    )

    assert len(grocery_list.items) == 2

    assert (
        grocery_list.items[0].quantity
        == Decimal("500")
    )

    assert (
        grocery_list.items[1].quantity
        == Decimal("1")
    )

    assert grocery_list.items[0].unit == "gram"
    assert grocery_list.items[1].unit == "kilogram"


# =========================================================
# OPTIMIZATION SERVICE ORCHESTRATION
# =========================================================


def test_optimize_grocery_list_success(origin):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_list = make_grocery_list([
        make_item(1, "1", "liter"),
        make_item(1, "500", "milliliter"),
    ])

    grocery_service.get_grocery_list_by_id.return_value = (
        grocery_list
    )

    result = service.optimize_grocery_list(
        grocery_list_id=15,
        user_id=1,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    grocery_service.get_grocery_list_by_id.assert_called_once_with(
        grocery_list_id=15,
        user_id=1,
    )

    basket_service.optimize.assert_called_once_with(
        requirements=[
            BasketRequirement(
                1,
                Decimal("1500"),
                "milliliter",
            )
        ],
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
        radius_miles=10,
        limit_per_retailer=5,
        max_locations=10,
        max_stores=2,
        currency="USD",
        allow_promotional=True,
        allow_unknown_stock=True,
    )

    assert result is sentinel.optimization_result


def test_optimize_forwards_custom_parameters(
    origin,
):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.return_value = (
        make_grocery_list([
            make_item(1, "500", "gram")
        ])
    )

    service.optimize_grocery_list(
        grocery_list_id=15,
        user_id=1,
        postal_code="12345",
        origin=origin,
        cost_per_mile=Decimal("0.75"),
        radius_miles=20,
        limit_per_retailer=3,
        max_locations=5,
        max_stores=3,
        currency="EUR",
        allow_promotional=False,
        allow_unknown_stock=False,
    )

    basket_service.optimize.assert_called_once_with(
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
        postal_code="12345",
        origin=origin,
        cost_per_mile=Decimal("0.75"),
        radius_miles=20,
        limit_per_retailer=3,
        max_locations=5,
        max_stores=3,
        currency="EUR",
        allow_promotional=False,
        allow_unknown_stock=False,
    )


def test_optimize_grocery_list_not_found(
    origin,
):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.side_effect = (
        GroceryListNotFoundError(
            "Grocery list does not exist"
        )
    )

    with pytest.raises(GroceryListNotFoundError):

        service.optimize_grocery_list(
            grocery_list_id=999,
            user_id=1,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )

    basket_service.optimize.assert_not_called()


def test_optimize_empty_grocery_list(origin):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.return_value = (
        make_grocery_list()
    )

    result = service.optimize_grocery_list(
        grocery_list_id=15,
        user_id=1,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    arguments = basket_service.optimize.call_args.kwargs

    assert arguments["requirements"] == []

    assert result is sentinel.optimization_result


def test_invalid_items_prevent_optimization(
    origin,
):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.return_value = (
        make_grocery_list([
            make_item(1, "-1", "gram")
        ])
    )

    with pytest.raises(ValueError):

        service.optimize_grocery_list(
            grocery_list_id=15,
            user_id=1,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )

    basket_service.optimize.assert_not_called()


def test_optimization_error_propagates(origin):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.return_value = (
        make_grocery_list([
            make_item(1, "500", "gram")
        ])
    )

    basket_service.optimize.side_effect = ValueError(
        "Invalid optimization parameters"
    )

    with pytest.raises(
        ValueError,
        match="Invalid optimization parameters",
    ):

        service.optimize_grocery_list(
            grocery_list_id=15,
            user_id=1,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )


def test_database_error_propagates(origin):

    service, grocery_service, basket_service = (
        make_service()
    )

    grocery_service.get_grocery_list_by_id.side_effect = (
        RuntimeError("Database unavailable")
    )

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):

        service.optimize_grocery_list(
            grocery_list_id=15,
            user_id=1,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )

    basket_service.optimize.assert_not_called()


# =========================================================
# DATABASE INTEGRATION
# =========================================================


def test_optimize_database_grocery_list(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    grocery_service = GroceryListService(
        db_session
    )

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    basket_service.optimize.return_value = (
        sentinel.optimization_result
    )

    service = GroceryListOptimizationService(
        grocery_list_service=grocery_service,
        basket_optimization_service=basket_service,
    )

    result = service.optimize_grocery_list(
        grocery_list_id=grocery_list.id,
        user_id=user.id,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    arguments = basket_service.optimize.call_args.kwargs

    assert arguments["requirements"] == [
        BasketRequirement(
            milk.id,
            Decimal("1500"),
            "milliliter",
        )
    ]

    assert result is sentinel.optimization_result


def test_database_grocery_list_ownership(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    service = GroceryListOptimizationService(
        grocery_list_service=GroceryListService(
            db_session
        ),
        basket_optimization_service=basket_service,
    )

    with pytest.raises(GroceryListNotFoundError):

        service.optimize_grocery_list(
            grocery_list_id=grocery_list.id,
            user_id=other_user.id,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )

    basket_service.optimize.assert_not_called()


def test_database_missing_grocery_list(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    service = GroceryListOptimizationService(
        grocery_list_service=GroceryListService(
            db_session
        ),
        basket_optimization_service=basket_service,
    )

    with pytest.raises(GroceryListNotFoundError):

        service.optimize_grocery_list(
            grocery_list_id=999999,
            user_id=user.id,
            postal_code="87111",
            origin=origin,
            cost_per_mile=Decimal("0.50"),
        )

    basket_service.optimize.assert_not_called()


def test_database_grocery_list_without_meal_plan(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    assert grocery_list.meal_plan_id is None

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    basket_service.optimize.return_value = (
        sentinel.optimization_result
    )

    service = GroceryListOptimizationService(
        grocery_list_service=GroceryListService(
            db_session
        ),
        basket_optimization_service=basket_service,
    )

    result = service.optimize_grocery_list(
        grocery_list_id=grocery_list.id,
        user_id=user.id,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert result is sentinel.optimization_result

    basket_service.optimize.assert_called_once()


def test_database_optimization_does_not_modify_items(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    basket_service = Mock(
        spec=BasketOptimizationService
    )

    basket_service.optimize.return_value = (
        sentinel.optimization_result
    )

    service = GroceryListOptimizationService(
        grocery_list_service=GroceryListService(
            db_session
        ),
        basket_optimization_service=basket_service,
    )

    service.optimize_grocery_list(
        grocery_list_id=grocery_list.id,
        user_id=user.id,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    db_session.expire_all()

    items = db_session.scalars(
        select(GroceryListItem).where(
            GroceryListItem.grocery_list_id
            == grocery_list.id
        )
    ).all()

    assert len(items) == 2

    quantities = {
        item.unit: item.quantity
        for item in items
    }

    assert quantities == {
        "liter": Decimal("1"),
        "milliliter": Decimal("500"),
    }


# =========================================================
# COMPLETE DATABASE AND OPTIMIZATION PIPELINE
# =========================================================


def test_database_to_shopping_recommendation(
    db_session,
    database_grocery_list,
    origin,
):

    user, other_user, milk, grocery_list = (
        database_grocery_list
    )

    near_store = RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Near Store",
        postal_code="87111",
        latitude=0,
        longitude=0.01,
    )

    far_store = RetailerLocation(
        retailer="kroger",
        location_id="200",
        name="Far Store",
        postal_code="87111",
        latitude=0,
        longitude=0.10,
    )

    product = RetailerProduct(
        retailer="kroger",
        product_id="0001111082556",
        name="Lactose Free Milk",
        package_size="1/2 gal",
    )

    def get_offer(
        product_id,
        location_id,
    ):

        locations = {
            "100": near_store,
            "200": far_store,
        }

        return RetailerOffer(
            product=product,
            location=locations[location_id],
            observed_at=datetime.now(timezone.utc),
            regular_price=Decimal("3.69"),
            promotional_price=Decimal("3.29"),
            currency="USD",
            in_stock=True,
            item_id=product_id,
        )

    provider = Mock(
        spec=RetailerProvider
    )

    provider.retailer_name = "kroger"

    provider.find_locations.return_value = [
        near_store,
        far_store,
    ]

    provider.get_product_offer.side_effect = (
        get_offer
    )

    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                milk.id,
                "kroger",
                "0001111082556",
            )
        ]
    )

    basket_service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    service = GroceryListOptimizationService(
        grocery_list_service=GroceryListService(
            db_session
        ),
        basket_optimization_service=basket_service,
    )

    result = service.optimize_grocery_list(
        grocery_list_id=grocery_list.id,
        user_id=user.id,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
        max_stores=2,
    )

    assert isinstance(
        result,
        BasketOptimizationResult,
    )

    assert len(result.candidate_locations) == 2

    assert result.optimization.is_complete

    requirements = (
        result.optimization.basket_result.requirements
    )

    assert requirements == (
        BasketRequirement(
            milk.id,
            Decimal("1500"),
            "milliliter",
        ),
    )

    best = result.optimization.best_plan

    assert best is not None

    assert best.route.locations == (near_store,)

    assert best.grocery_cost == Decimal("3.29")

    assert best.travel_cost > Decimal("0")

    assert best.total_cost == (
        best.grocery_cost + best.travel_cost
    )

    assert len(best.basket_plan.purchases) == 1

    purchase = best.basket_plan.purchases[0].purchase

    assert purchase.package_count == 1

    assert purchase.required_quantity == Decimal("1500")

    assert purchase.purchased_quantity == Decimal(
        "1892.705892"
    )

    assert purchase.surplus_quantity == Decimal(
        "392.705892"
    )

    provider.find_locations.assert_called_once()

    assert provider.get_product_offer.call_count == 2

    count = db_session.scalar(
        select(func.count())
        .select_from(GroceryListItem)
        .where(
            GroceryListItem.grocery_list_id
            == grocery_list.id
        )
    )

    assert count == 2