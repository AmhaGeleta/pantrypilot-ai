from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select

from backend.models.user import User
from backend.models.ingredient import Ingredient
from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem
from backend.models.pantry_item import PantryItem

from backend.repositories.grocery_list_item import (
    GroceryListItemRepository,
)


def create_user(
    db_session,
    email="generation_test@example.com",
):
    user = User(
        email=email,
        full_name="Grocery Generation Test User",
    )

    db_session.add(user)
    db_session.flush()

    return user


def create_ingredient(
    db_session,
    name="Chicken Breast",
    category="Meat",
    default_unit="gram",
):
    ingredient = Ingredient(
        name=name,
        category=category,
        default_unit=default_unit,
    )

    db_session.add(ingredient)
    db_session.flush()

    return ingredient


def create_recipe(
    client,
    user_id,
    ingredients,
    servings=2,
    title="Test Recipe",
):
    payload = {
        "user_id": user_id,
        "source": "user",
        "title": title,
        "description": "Recipe for generation testing",
        "instructions": ["Prepare ingredients", "Cook meal"],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": servings,
        "ingredients": ingredients,
    }

    response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    assert response.status_code == 201, response.text

    return response.json()


def create_meal_plan(client, user_id):

    start_date = date.today()
    end_date = start_date + timedelta(days=6)

    payload = {
        "user_id": user_id,
        "name": "Weekly Test Meal Plan",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }

    response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert response.status_code == 201, response.text

    return response.json()


def add_meal_plan_entry(
    client,
    user_id,
    meal_plan_id,
    recipe_id,
    scheduled_date,
    servings=2,
    meal_type="dinner",
):
    payload = {
        "recipe_id": recipe_id,
        "scheduled_date": scheduled_date,
        "meal_type": meal_type,
        "servings": servings,
    }

    response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries",
        params={"user_id": user_id},
        json=payload,
    )

    assert response.status_code == 201, response.text

    return response.json()


def create_pantry_item(
    db_session,
    user_id,
    ingredient_id,
    quantity,
    unit="gram",
    expiration_date=None,
):
    pantry_item = PantryItem(
        user_id=user_id,
        ingredient_id=ingredient_id,
        quantity=quantity,
        unit=unit,
        expiration_date=expiration_date,
    )

    db_session.add(pantry_item)
    db_session.flush()

    return pantry_item


def test_generate_grocery_list_from_single_recipe(
    client,
    db_session,
):
    # 1. Create user.
    user = create_user(db_session)

    # 2. Create ingredients.
    chicken = create_ingredient(db_session)

    rice = create_ingredient(
        db_session,
        name="Rice",
        category="Grains",
        default_unit="gram",
    )

    # 3. Create recipe.
    recipe = create_recipe(
        client,
        user_id=user.id,
        title="Chicken Dinner",
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 300,
                "unit": "gram",
            },
            {
                "ingredient_id": rice.id,
                "quantity": 200,
                "unit": "gram",
            },
        ],
    )

    # 4. Create meal plan.
    meal_plan = create_meal_plan(
        client,
        user.id,
    )

    # 5. Add recipe to meal plan.
    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    # 6. Generate grocery list.
    payload = {
        "meal_plan_id": meal_plan["id"],
        "name": "Generated Grocery List",
        "deduct_pantry_inventory": False,
    }

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json=payload,
    )

    # 7. Validate HTTP response.
    assert response.status_code == 201, response.text

    data = response.json()

    assert data["user_id"] == user.id
    assert data["meal_plan_id"] == meal_plan["id"]
    assert data["name"] == "Generated Grocery List"
    assert len(data["items"]) == 2

    # 8. Validate generated ingredients.
    items = {
        item["ingredient_id"]: item
        for item in data["items"]
    }

    assert Decimal(
        items[chicken.id]["quantity"]
    ) == Decimal("300.00")

    assert items[chicken.id]["unit"] == "gram"

    assert Decimal(
        items[rice.id]["quantity"]
    ) == Decimal("200.00")

    assert items[rice.id]["unit"] == "gram"

    # 9. Verify database persistence.
    persisted_list = db_session.get(
        GroceryList,
        data["id"],
    )

    assert persisted_list is not None
    assert persisted_list.user_id == user.id
    assert persisted_list.meal_plan_id == meal_plan["id"]

    statement = select(GroceryListItem).where(
        GroceryListItem.grocery_list_id == data["id"]
    )

    persisted_items = db_session.scalars(
        statement
    ).all()

    assert len(persisted_items) == 2

    persisted_quantities = {
        item.ingredient_id: item.quantity
        for item in persisted_items
    }

    assert persisted_quantities[chicken.id] == Decimal("300.00")
    assert persisted_quantities[rice.id] == Decimal("200.00")


def test_generate_grocery_list_adjusts_servings(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 300,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=6,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Serving Adjustment Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("900.00")
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_aggregates_ingredients(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe_one = create_recipe(
        client,
        user_id=user.id,
        title="Chicken Lunch",
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 300,
                "unit": "gram",
            },
        ],
    )

    recipe_two = create_recipe(
        client,
        user_id=user.id,
        title="Chicken Dinner",
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 500,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe_one["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
        meal_type="lunch",
    )

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe_two["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
        meal_type="dinner",
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Ingredient Aggregation Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("800.00")
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_combines_scaling_and_conversion(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe_one = create_recipe(
        client,
        user_id=user.id,
        title="Chicken Recipe One",
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 300,
                "unit": "gram",
            },
        ],
    )

    recipe_two = create_recipe(
        client,
        user_id=user.id,
        title="Chicken Recipe Two",
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 0.5,
                "unit": "kilogram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe_one["id"],
        scheduled_date=meal_plan["start_date"],
        servings=4,
        meal_type="lunch",
    )

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe_two["id"],
        scheduled_date=meal_plan["start_date"],
        servings=6,
        meal_type="dinner",
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Combined Calculation Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("2100.00")
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_deducts_partial_inventory(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 900,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    pantry_item = create_pantry_item(
        db_session,
        user_id=user.id,
        ingredient_id=chicken.id,
        quantity=Decimal("300"),
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Partial Pantry Deduction",
            "deduct_pantry_inventory": True,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("600.00")
    assert items[0]["unit"] == "gram"

    # Verify pantry inventory remains unchanged.
    db_session.refresh(pantry_item)

    assert pantry_item.quantity == Decimal("300.00")


@pytest.mark.parametrize(
    "pantry_quantity,deduct_inventory,expected_quantity",
    [
        (Decimal("500"), True, Decimal("0")),
        (Decimal("800"), True, Decimal("0")),
        (Decimal("300"), False, Decimal("500")),
    ],
    ids=[
        "exact-inventory",
        "excess-inventory",
        "deduction-disabled",
    ],
)
def test_generate_grocery_list_inventory_scenarios(
    client,
    db_session,
    pantry_quantity,
    deduct_inventory,
    expected_quantity,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 500,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    pantry_item = create_pantry_item(
        db_session,
        user_id=user.id,
        ingredient_id=chicken.id,
        quantity=pantry_quantity,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Inventory Scenario Test",
            "deduct_pantry_inventory": deduct_inventory,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    if expected_quantity == 0:
        assert items == []
    else:
        assert len(items) == 1
        assert items[0]["ingredient_id"] == chicken.id
        assert Decimal(
            items[0]["quantity"]
        ) == expected_quantity
        assert items[0]["unit"] == "gram"

    db_session.refresh(pantry_item)

    assert pantry_item.quantity == pantry_quantity


def test_generate_grocery_list_converts_pantry_units(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 1400,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    create_pantry_item(
        db_session,
        user_id=user.id,
        ingredient_id=chicken.id,
        quantity=Decimal("0.5"),
        unit="kilogram",
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Pantry Unit Conversion Test",
            "deduct_pantry_inventory": True,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("900.00")
    assert items[0]["unit"] == "gram"


@pytest.mark.parametrize(
    "expiration_offset,expected_quantity",
    [
        (-7, Decimal("500")),
        (-3, Decimal("500")),
        (0, Decimal("300")),
        (3, Decimal("300")),
        (None, Decimal("300")),
    ],
    ids=[
        "already-expired",
        "expires-during-meal-plan",
        "expires-on-end-date",
        "expires-after-end-date",
        "no-expiration-date",
    ],
)
def test_generate_grocery_list_handles_pantry_expiration(
    client,
    db_session,
    expiration_offset,
    expected_quantity,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 500,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    end_date = date.fromisoformat(
        meal_plan["end_date"]
    )

    expiration_date = (
        end_date + timedelta(days=expiration_offset)
        if expiration_offset is not None
        else None
    )

    create_pantry_item(
        db_session,
        user_id=user.id,
        ingredient_id=chicken.id,
        quantity=Decimal("200"),
        expiration_date=expiration_date,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Expiration Handling Test",
            "deduct_pantry_inventory": True,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(
        items[0]["quantity"]
    ) == expected_quantity
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_deducts_only_eligible_inventory(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 1000,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    end_date = date.fromisoformat(
        meal_plan["end_date"]
    )

    inventory_records = [
        (Decimal("200"), end_date - timedelta(days=7)),
        (Decimal("300"), end_date - timedelta(days=3)),
        (Decimal("400"), end_date + timedelta(days=3)),
        (Decimal("100"), None),
    ]

    for quantity, expiration_date in inventory_records:

        create_pantry_item(
            db_session,
            user_id=user.id,
            ingredient_id=chicken.id,
            quantity=quantity,
            expiration_date=expiration_date,
        )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Mixed Expiration Test",
            "deduct_pantry_inventory": True,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("500.00")
    assert items[0]["unit"] == "gram"


@pytest.mark.parametrize(
    "quantity,unit,expected_quantity,expected_unit",
    [
        (1, "gram", Decimal("1.00"), "gram"),
        (1, "ounce", Decimal("28.35"), "gram"),
        (1, "cup", Decimal("236.59"), "milliliter"),
        (1, "milligram", Decimal("0.01"), "gram"),
        (1, "teaspoon", Decimal("4.93"), "milliliter"),
    ],
    ids=[
        "exact-quantity",
        "ounce-conversion",
        "cup-conversion",
        "minimum-positive-quantity",
        "teaspoon-conversion",
    ],
)
def test_generate_grocery_list_rounds_quantities(
    client,
    db_session,
    quantity,
    unit,
    expected_quantity,
    expected_unit,
):
    user = create_user(db_session)

    ingredient = create_ingredient(
        db_session,
        name="Test Ingredient",
        category="Other",
        default_unit=unit,
    )

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": ingredient.id,
                "quantity": quantity,
                "unit": unit,
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Quantity Rounding Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 201, response.text

    data = response.json()
    items = data["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == ingredient.id

    assert Decimal(
        items[0]["quantity"]
    ) == expected_quantity

    assert items[0]["unit"] == expected_unit

    # Verify persisted quantity.
    persisted_item = db_session.get(
        GroceryListItem,
        items[0]["id"],
    )

    assert persisted_item is not None
    assert persisted_item.quantity == expected_quantity
    assert persisted_item.unit == expected_unit


def test_generate_grocery_list_rounds_after_aggregation(
    client,
    db_session,
):
    user = create_user(db_session)

    ingredient = create_ingredient(
        db_session,
        name="Test Spice",
        category="Spices",
        default_unit="milligram",
    )

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": ingredient.id,
                "quantity": 1,
                "unit": "milligram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    for meal_type in ["breakfast", "lunch", "dinner"]:

        add_meal_plan_entry(
            client,
            user_id=user.id,
            meal_plan_id=meal_plan["id"],
            recipe_id=recipe["id"],
            scheduled_date=meal_plan["start_date"],
            servings=2,
            meal_type=meal_type,
        )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Rounding After Aggregation Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == ingredient.id
    assert Decimal(items[0]["quantity"]) == Decimal("0.01")
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_rejects_quantity_overflow(
    client,
    db_session,
):
    user = create_user(db_session)
    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 100000,
                "unit": "kilogram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Quantity Overflow Test",
            "deduct_pantry_inventory": False,
        },
    )

    assert response.status_code == 422, response.text

    assert response.json()["detail"] == (
        "Quantity exceeds maximum supported value"
    )

    # Verify no grocery list was created.
    grocery_lists = db_session.scalars(
        select(GroceryList)
    ).all()

    assert grocery_lists == []

    # Verify no grocery list items were created.
    grocery_list_items = db_session.scalars(
        select(GroceryListItem)
    ).all()

    assert grocery_list_items == []


def test_generate_grocery_list_user_not_found(
    client,
):
    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": 999999},
        json={
            "meal_plan_id": 1,
            "name": "Invalid User Test",
        },
    )

    assert response.status_code == 404, response.text

    assert response.json()["detail"] == (
        "User does not exist"
    )


def test_generate_grocery_list_meal_plan_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": 999999,
            "name": "Invalid Meal Plan Test",
        },
    )

    assert response.status_code == 404, response.text


def test_generate_grocery_list_rejects_another_users_meal_plan(
    client,
    db_session,
):
    owner = create_user(
        db_session,
        email="owner@example.com",
    )

    other_user = create_user(
        db_session,
        email="other@example.com",
    )

    meal_plan = create_meal_plan(
        client,
        owner.id,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": other_user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Cross User Test",
        },
    )

    assert response.status_code == 404, response.text

    grocery_lists = db_session.scalars(
        select(GroceryList)
    ).all()

    assert grocery_lists == []


def test_generate_grocery_list_rejects_empty_meal_plan(
    client,
    db_session,
):
    user = create_user(db_session)

    meal_plan = create_meal_plan(
        client,
        user.id,
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Empty Meal Plan Test",
        },
    )

    assert response.status_code == 422, response.text

    assert response.json()["detail"] == (
        "Meal plan does not contain ingredient requirements"
    )

    grocery_lists = db_session.scalars(
        select(GroceryList)
    ).all()

    assert grocery_lists == []


def test_generate_grocery_list_rejects_unsupported_unit(
    client,
    db_session,
):
    user = create_user(db_session)

    ingredient = create_ingredient(
        db_session,
        name="Salt",
        category="Spices",
        default_unit="gram",
    )

    recipe = create_recipe(
        client,
        user_id=user.id,
        ingredients=[
            {
                "ingredient_id": ingredient.id,
                "quantity": 2,
                "unit": "pinch",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Unsupported Unit Test",
        },
    )

    assert response.status_code == 422, response.text

    assert response.json()["detail"] == (
        "Unsupported unit: pinch"
    )

    grocery_lists = db_session.scalars(
        select(GroceryList)
    ).all()

    assert grocery_lists == []


@pytest.mark.parametrize(
    "payload",
    [
        {
            "meal_plan_id": 0,
            "name": "Invalid ID",
        },
        {
            "meal_plan_id": 1,
            "name": "   ",
        },
        {
            "meal_plan_id": 1,
        },
        {
            "name": "Missing Meal Plan",
        },
    ],
    ids=[
        "invalid-meal-plan-id",
        "blank-name",
        "missing-name",
        "missing-meal-plan-id",
    ],
)
def test_generate_grocery_list_rejects_invalid_request(
    client,
    db_session,
    payload,
):
    user = create_user(db_session)

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json=payload,
    )

    assert response.status_code == 422, response.text


def test_generate_grocery_list_requires_user_id(
    client,
):
    response = client.post(
        "/api/v1/grocery-lists/generate",
        json={
            "meal_plan_id": 1,
            "name": "Missing User ID Test",
        },
    )

    assert response.status_code == 422, response.text


def test_generate_grocery_list_ignores_other_users_inventory(
    client,
    db_session,
):
    user = create_user(
        db_session,
        email="user_a@example.com",
    )

    other_user = create_user(
        db_session,
        email="user_b@example.com",
    )

    chicken = create_ingredient(db_session)

    recipe = create_recipe(
        client,
        user_id=user.id,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 500,
                "unit": "gram",
            },
        ],
    )

    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
    )

    create_pantry_item(
        db_session,
        user_id=user.id,
        ingredient_id=chicken.id,
        quantity=Decimal("100"),
    )

    create_pantry_item(
        db_session,
        user_id=other_user.id,
        ingredient_id=chicken.id,
        quantity=Decimal("900"),
    )

    response = client.post(
        "/api/v1/grocery-lists/generate",
        params={"user_id": user.id},
        json={
            "meal_plan_id": meal_plan["id"],
            "name": "Pantry Isolation Test",
            "deduct_pantry_inventory": True,
        },
    )

    assert response.status_code == 201, response.text

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["ingredient_id"] == chicken.id
    assert Decimal(items[0]["quantity"]) == Decimal("400.00")
    assert items[0]["unit"] == "gram"


def test_generate_grocery_list_rolls_back_on_item_failure(
    client,
    db_session,
    monkeypatch,
):
    # 1. Create user and ingredients.
    user = create_user(db_session)

    chicken = create_ingredient(db_session)

    rice = create_ingredient(
        db_session,
        name="Rice",
        category="Grains",
        default_unit="gram",
    )

    # 2. Create recipe containing two ingredients.
    recipe = create_recipe(
        client,
        user_id=user.id,
        servings=2,
        ingredients=[
            {
                "ingredient_id": chicken.id,
                "quantity": 300,
                "unit": "gram",
            },
            {
                "ingredient_id": rice.id,
                "quantity": 200,
                "unit": "gram",
            },
        ],
    )

    # 3. Create meal plan.
    meal_plan = create_meal_plan(client, user.id)

    add_meal_plan_entry(
        client,
        user_id=user.id,
        meal_plan_id=meal_plan["id"],
        recipe_id=recipe["id"],
        scheduled_date=meal_plan["start_date"],
        servings=2,
    )

    # 4. Save the original repository method.
    original_create = GroceryListItemRepository.create

    call_count = 0

    # 5. Define a replacement method.
    def failing_create(self, item):
        nonlocal call_count

        call_count += 1

        if call_count == 2:
            raise RuntimeError(
                "Simulated grocery list item failure"
            )

        return original_create(self, item)

    # 6. Temporarily replace the repository method.
    monkeypatch.setattr(
        GroceryListItemRepository,
        "create",
        failing_create,
    )

    # 7. Attempt grocery list generation.
    with pytest.raises(
        RuntimeError,
        match="Simulated grocery list item failure",
    ):
        client.post(
            "/api/v1/grocery-lists/generate",
            params={"user_id": user.id},
            json={
                "meal_plan_id": meal_plan["id"],
                "name": "Transaction Rollback Test",
                "deduct_pantry_inventory": False,
            },
        )

    # 8. Verify both insertion attempts occurred.
    assert call_count == 2

    # 9. Verify grocery list was rolled back.
    grocery_lists = db_session.scalars(
        select(GroceryList)
    ).all()

    assert grocery_lists == []

    # 10. Verify first item was also rolled back.
    grocery_list_items = db_session.scalars(
        select(GroceryListItem)
    ).all()

    assert grocery_list_items == []