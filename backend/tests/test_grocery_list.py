from sqlalchemy import select

from decimal import Decimal

from backend.models.user import User
from backend.models.ingredient import Ingredient
from backend.models.grocery_list import GroceryList
from backend.models.grocery_list_item import GroceryListItem


def create_user(
    db_session,
    email="grocery_list_test@example.com",
):
    user = User(
        email=email,
        full_name="Grocery List Test User",
    )

    db_session.add(user)
    db_session.flush()

    return user


def create_meal_plan(client, user_id):
    payload = {
        "user_id": user_id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert response.status_code == 201

    return response.json()


def create_grocery_list(
    client,
    user_id,
    name="Weekly Groceries",
):
    payload = {
        "user_id": user_id,
        "name": name,
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 201

    return response.json()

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


def add_grocery_list_item(
    client,
    grocery_list_id,
    user_id,
    ingredient_id,
    quantity=250,
    unit="gram",
):
    payload = {
        "ingredient_id": ingredient_id,
        "quantity": quantity,
        "unit": unit,
    }

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/items"
        f"?user_id={user_id}",
        json=payload,
    )

    assert response.status_code == 201

    return response.json()


def test_create_grocery_list(client, db_session):
    user = create_user(db_session)

    payload = {
        "user_id": user.id,
        "name": "Weekly Groceries",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["name"] == "Weekly Groceries"
    assert data["meal_plan_id"] is None
    assert data["created_at"] is not None
    assert data["items"] == []

    # Verify database persistence.
    db_session.expire_all()

    grocery_list = db_session.get(
        GroceryList,
        data["id"],
    )

    assert grocery_list is not None
    assert grocery_list.name == "Weekly Groceries"
    assert grocery_list.meal_plan_id is None


def test_create_grocery_list_with_meal_plan(
    client,
    db_session,
):
    user = create_user(db_session)

    meal_plan = create_meal_plan(
        client,
        user.id,
    )

    payload = {
        "user_id": user.id,
        "meal_plan_id": meal_plan["id"],
        "name": "Meal Plan Groceries",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["meal_plan_id"] == meal_plan["id"]
    assert data["name"] == "Meal Plan Groceries"
    assert data["items"] == []


def test_create_grocery_list_with_nonexistent_user(
    client,
):
    payload = {
        "user_id": 999,
        "name": "Weekly Groceries",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "User does not exist"
    )


def test_create_grocery_list_with_nonexistent_meal_plan(
    client,
    db_session,
):
    user = create_user(db_session)

    payload = {
        "user_id": user.id,
        "meal_plan_id": 999,
        "name": "Weekly Groceries",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Meal plan does not exist or does not belong to this user"
    )

def test_create_grocery_list_with_another_users_meal_plan(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    meal_plan = create_meal_plan(
        client,
        another_user.id,
    )

    payload = {
        "user_id": user.id,
        "meal_plan_id": meal_plan["id"],
        "name": "Unauthorized Grocery List",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Meal plan does not exist or does not belong to this user"
    )


def test_create_grocery_list_with_blank_name(
    client,
    db_session,
):
    user = create_user(db_session)

    payload = {
        "user_id": user.id,
        "name": "   ",
    }

    response = client.post(
        "/api/v1/grocery-lists/",
        json=payload,
    )

    assert response.status_code == 422


def test_get_grocery_lists(client, db_session):
    user = create_user(db_session)

    first_list = create_grocery_list(
        client,
        user.id,
        name="Weekly Groceries",
    )

    second_list = create_grocery_list(
        client,
        user.id,
        name="Weekend Groceries",
    )

    response = client.get(
        f"/api/v1/grocery-lists/?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2

    assert {item["id"] for item in data} == {
        first_list["id"],
        second_list["id"],
    }

    assert all(
        item["user_id"] == user.id
        for item in data
    )


def test_get_grocery_list_by_id(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == grocery_list_id
    assert data["user_id"] == user.id
    assert data["name"] == "Weekly Groceries"
    assert data["meal_plan_id"] is None
    assert data["items"] == []


def test_get_grocery_list_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    response = client.get(
        f"/api/v1/grocery-lists/999?user_id={user.id}"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_get_grocery_list_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={another_user.id}"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_get_grocery_lists_only_returns_users_lists(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    first_list = create_grocery_list(
        client,
        user.id,
        name="User One Groceries",
    )

    create_grocery_list(
        client,
        another_user.id,
        name="User Two Groceries",
    )

    response = client.get(
        f"/api/v1/grocery-lists/?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["id"] == first_list["id"]
    assert data[0]["user_id"] == user.id
    assert data[0]["name"] == "User One Groceries"


def test_update_grocery_list(client, db_session):
    user = create_user(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}",
        json={"name": "Updated Weekly Groceries"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == grocery_list_id
    assert data["user_id"] == user.id
    assert data["name"] == "Updated Weekly Groceries"
    assert data["meal_plan_id"] is None
    assert data["items"] == []

    # Verify database persistence.
    db_session.expire_all()

    updated_grocery_list = db_session.get(
        GroceryList,
        grocery_list_id,
    )

    assert updated_grocery_list is not None
    assert updated_grocery_list.name == (
        "Updated Weekly Groceries"
    )


def test_update_grocery_list_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    response = client.patch(
        f"/api/v1/grocery-lists/999?user_id={user.id}",
        json={"name": "Updated Groceries"},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_update_grocery_list_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={another_user.id}",
        json={"name": "Unauthorized Update"},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )

    # Verify the original grocery list remains unchanged.
    get_response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert get_response.json()["name"] == "Weekly Groceries"


def test_update_grocery_list_with_empty_payload(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}",
        json={},
    )

    assert response.status_code == 422

    assert response.json()["detail"] == (
        "No fields provided for update"
    )


def test_update_grocery_list_with_null_name(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}",
        json={"name": None},
    )

    assert response.status_code == 422


def test_delete_grocery_list(client, db_session):
    user = create_user(db_session)
    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert response.status_code == 204
    assert response.content == b""

    get_response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert get_response.status_code == 404

    db_session.expire_all()

    assert db_session.get(
        GroceryList,
        grocery_list_id,
    ) is None


def test_delete_grocery_list_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    response = client.delete(
        f"/api/v1/grocery-lists/999?user_id={user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_delete_grocery_list_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={another_user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )

    get_response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert get_response.json()["id"] == grocery_list_id


def test_delete_grocery_list_cascades_items(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)

    grocery_list_id = grocery_list["id"]
    ingredient_id = ingredient.id

    first_item = GroceryListItem(
        grocery_list_id=grocery_list_id,
        ingredient_id=ingredient_id,
        quantity=250,
        unit="gram",
    )

    second_item = GroceryListItem(
        grocery_list_id=grocery_list_id,
        ingredient_id=ingredient_id,
        quantity=500,
        unit="gram",
    )

    db_session.add_all([first_item, second_item])
    db_session.commit()

    statement = select(GroceryListItem).where(
        GroceryListItem.grocery_list_id == grocery_list_id
    )

    existing_items = db_session.scalars(statement).all()

    assert len(existing_items) == 2

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert response.status_code == 204

    db_session.expire_all()

    assert db_session.get(
        GroceryList,
        grocery_list_id,
    ) is None

    remaining_items = db_session.scalars(statement).all()

    assert remaining_items == []

    assert db_session.get(
        Ingredient,
        ingredient_id,
    ) is not None


def test_add_grocery_list_item(client, db_session):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    payload = {
        "ingredient_id": ingredient.id,
        "quantity": 250,
        "unit": "gram",
    }

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/items"
        f"?user_id={user.id}",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] == grocery_list_id
    assert data["user_id"] == user.id
    assert len(data["items"]) == 1

    item = data["items"][0]

    assert item["id"] is not None
    assert item["grocery_list_id"] == grocery_list_id
    assert item["ingredient_id"] == ingredient.id
    assert Decimal(item["quantity"]) == Decimal("250")
    assert item["unit"] == "gram"

    # Verify nested ingredient.
    assert item["ingredient"]["id"] == ingredient.id
    assert item["ingredient"]["name"] == "Chicken Breast"

    # Verify database persistence.
    db_session.expire_all()

    persisted_item = db_session.get(
        GroceryListItem,
        item["id"],
    )

    assert persisted_item is not None
    assert persisted_item.quantity == Decimal("250")


def test_add_multiple_grocery_list_items(
    client,
    db_session,
):
    user = create_user(db_session)

    first_ingredient = create_ingredient(
        db_session,
        name="Chicken Breast",
    )

    second_ingredient = create_ingredient(
        db_session,
        name="Rice",
        category="Grain",
    )

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        first_ingredient.id,
        quantity=250,
    )

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        second_ingredient.id,
        quantity=500,
    )

    assert len(data["items"]) == 2

    ingredient_ids = {
        item["ingredient_id"]
        for item in data["items"]
    }

    assert ingredient_ids == {
        first_ingredient.id,
        second_ingredient.id,
    }


def test_add_grocery_list_item_to_nonexistent_list(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    payload = {
        "ingredient_id": ingredient.id,
        "quantity": 250,
        "unit": "gram",
    }

    response = client.post(
        f"/api/v1/grocery-lists/999/items"
        f"?user_id={user.id}",
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_add_grocery_list_item_with_nonexistent_ingredient(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    payload = {
        "ingredient_id": 999,
        "quantity": 250,
        "unit": "gram",
    }

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/items"
        f"?user_id={user.id}",
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Ingredient does not exist"
    )

    # Verify no item was created.
    get_response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert get_response.json()["items"] == []


def test_add_grocery_list_item_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    payload = {
        "ingredient_id": ingredient.id,
        "quantity": 250,
        "unit": "gram",
    }

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/items"
        f"?user_id={another_user.id}",
        json=payload,
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )

    # Verify the original grocery list remains unchanged.
    get_response = client.get(
        f"/api/v1/grocery-lists/{grocery_list_id}"
        f"?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert get_response.json()["items"] == []


def test_add_grocery_list_item_with_invalid_quantity(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(
        client,
        user.id,
    )

    grocery_list_id = grocery_list["id"]

    payload = {
        "ingredient_id": ingredient.id,
        "quantity": 0,
        "unit": "gram",
    }

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/items"
        f"?user_id={user.id}",
        json=payload,
    )

    assert response.status_code == 422


def test_update_grocery_list_item(client, db_session):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    payload = {
        "quantity": 2.5,
        "unit": "kilogram",
    }

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={user.id}",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == grocery_list_id
    assert len(data["items"]) == 1

    item = data["items"][0]

    assert item["id"] == item_id
    assert item["ingredient_id"] == ingredient.id
    assert Decimal(item["quantity"]) == Decimal("2.5")
    assert item["unit"] == "kilogram"

    # Verify database persistence.
    db_session.expire_all()

    updated_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert updated_item is not None
    assert updated_item.quantity == Decimal("2.5")
    assert updated_item.unit == "kilogram"


def test_update_grocery_list_item_ingredient(
    client,
    db_session,
):
    user = create_user(db_session)

    first_ingredient = create_ingredient(
        db_session,
        name="Chicken Breast",
    )

    second_ingredient = create_ingredient(
        db_session,
        name="Salmon",
        category="Seafood",
    )

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        first_ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={user.id}",
        json={
            "ingredient_id": second_ingredient.id,
        },
    )

    assert response.status_code == 200

    item = response.json()["items"][0]

    assert item["id"] == item_id
    assert item["ingredient_id"] == second_ingredient.id
    assert item["ingredient"]["name"] == "Salmon"

    # Verify fields omitted from PATCH remain unchanged.
    assert Decimal(item["quantity"]) == Decimal("250")
    assert item["unit"] == "gram"


def test_update_grocery_list_item_in_nonexistent_list(
    client,
    db_session,
):
    user = create_user(db_session)

    response = client.patch(
        f"/api/v1/grocery-lists/999/items/999"
        f"?user_id={user.id}",
        json={"quantity": 500},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )


def test_update_grocery_list_item_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/999"
        f"?user_id={user.id}",
        json={"quantity": 500},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list item does not exist"
    )


def test_update_grocery_list_item_in_wrong_list(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    first_list = create_grocery_list(
        client,
        user.id,
        name="First Grocery List",
    )

    second_list = create_grocery_list(
        client,
        user.id,
        name="Second Grocery List",
    )

    data = add_grocery_list_item(
        client,
        first_list["id"],
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{second_list['id']}/items/{item_id}"
        f"?user_id={user.id}",
        json={"quantity": 500},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list item does not exist"
    )

    # Verify the original item remains unchanged.
    db_session.expire_all()

    original_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert original_item is not None
    assert original_item.quantity == Decimal("250")


def test_update_grocery_list_item_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={another_user.id}",
        json={"quantity": 500},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )

    db_session.expire_all()

    original_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert original_item is not None
    assert original_item.quantity == Decimal("250")


def test_update_grocery_list_item_with_nonexistent_ingredient(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={user.id}",
        json={"ingredient_id": 999},
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Ingredient does not exist"
    )

    # Verify the original ingredient association is preserved.
    db_session.expire_all()

    original_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert original_item is not None
    assert original_item.ingredient_id == ingredient.id


def test_update_grocery_list_item_with_empty_payload(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.patch(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={user.id}",
        json={},
    )

    assert response.status_code == 422

    assert response.json()["detail"] == (
        "No fields provided for update"
    )


def test_delete_grocery_list_item(client, db_session):
    user = create_user(db_session)

    first_ingredient = create_ingredient(
        db_session,
        name="Chicken Breast",
    )

    second_ingredient = create_ingredient(
        db_session,
        name="Rice",
        category="Grain",
    )

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        first_ingredient.id,
    )

    first_item_id = data["items"][0]["id"]
    first_ingredient_id = first_ingredient.id

    add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        second_ingredient.id,
    )

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{first_item_id}"
        f"?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == grocery_list_id
    assert len(data["items"]) == 1

    # Verify the other item remains unchanged.
    assert data["items"][0]["ingredient_id"] == (
        second_ingredient.id
    )

    # Verify database deletion.
    db_session.expire_all()

    assert db_session.get(
        GroceryListItem,
        first_item_id,
    ) is None

    # Verify the ingredient catalog is preserved.
    assert db_session.get(
        Ingredient,
        first_ingredient_id,
    ) is not None

    # Verify the parent grocery list is preserved.
    assert db_session.get(
        GroceryList,
        grocery_list_id,
    ) is not None


def test_delete_grocery_list_item_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/999"
        f"?user_id={user.id}"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list item does not exist"
    )


def test_delete_grocery_list_item_in_wrong_list(
    client,
    db_session,
):
    user = create_user(db_session)
    ingredient = create_ingredient(db_session)

    first_list = create_grocery_list(
        client,
        user.id,
        name="First Grocery List",
    )

    second_list = create_grocery_list(
        client,
        user.id,
        name="Second Grocery List",
    )

    data = add_grocery_list_item(
        client,
        first_list["id"],
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.delete(
        f"/api/v1/grocery-lists/{second_list['id']}/items/{item_id}"
        f"?user_id={user.id}"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list item does not exist"
    )

    # Verify the original item was not deleted.
    db_session.expire_all()

    original_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert original_item is not None
    assert original_item.grocery_list_id == first_list["id"]


def test_delete_grocery_list_item_by_different_user_returns_not_found(
    client,
    db_session,
):
    user = create_user(db_session)

    another_user = create_user(
        db_session,
        email="another_user@example.com",
    )

    ingredient = create_ingredient(db_session)

    grocery_list = create_grocery_list(client, user.id)
    grocery_list_id = grocery_list["id"]

    data = add_grocery_list_item(
        client,
        grocery_list_id,
        user.id,
        ingredient.id,
    )

    item_id = data["items"][0]["id"]

    response = client.delete(
        f"/api/v1/grocery-lists/{grocery_list_id}/items/{item_id}"
        f"?user_id={another_user.id}"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Grocery list does not exist or does not belong to this user"
    )

    # Verify the original item was preserved.
    db_session.expire_all()

    original_item = db_session.get(
        GroceryListItem,
        item_id,
    )

    assert original_item is not None
    assert original_item.grocery_list_id == grocery_list_id