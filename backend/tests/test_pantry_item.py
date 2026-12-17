
from backend.models.user import User
from backend.models.ingredient import Ingredient
from backend.models.pantry_item import PantryItem
from datetime import date

def test_create_pantry_item(client, db_session):
    # Arrange: create a user
    user = User(
        email="test@example.com",
        full_name="Test User",
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    # Arrange: create an ingredient
    ingredient = Ingredient(
        name="Chicken Breast",
        category="Meat",
        default_unit="gram",
    )

    db_session.add(ingredient)
    db_session.commit()
    db_session.refresh(ingredient)

    # Arrange: prepare request payload
    payload = {
        "user_id": user.id,
        "ingredient_id": ingredient.id,
        "quantity": "500.00",
        "unit": "gram",
        "expiration_date": "2026-12-15",
    }

    # Act: call the API
    response = client.post(
        "/api/v1/pantry-items/",
        json=payload,
    )

    # Assert: verify response
    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["ingredient_id"] == ingredient.id
    assert float(data["quantity"]) == 500.00
    assert data["unit"] == "gram"
    assert data["expiration_date"] == "2026-12-15"
    assert data["ingredient"]["name"] == "Chicken Breast"
    assert "created_at" in data


def test_create_pantry_item_with_nonexistent_user(client, db_session):
    ingredient = Ingredient(
        name="Broccoli",
        category="Vegetable",
        default_unit="gram",
    )

    db_session.add(ingredient)
    db_session.commit()
    db_session.refresh(ingredient)

    payload = {
        "user_id": 999999,
        "ingredient_id": ingredient.id,
        "quantity": "250.00",
        "unit": "gram",
        "expiration_date": "2026-12-15",
    }

    response = client.post(
        "/api/v1/pantry-items/",
        json=payload,
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "User does not exist"
    }


def test_create_pantry_item_with_nonexistent_ingredient(client, db_session):
    user = User(
        email="ingredient-test@example.com",
        full_name="Ingredient Test User",
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    payload = {
        "user_id": user.id,
        "ingredient_id": 999999,
        "quantity": "250.00",
        "unit": "gram",
        "expiration_date": "2026-12-15",
    }

    response = client.post(
        "/api/v1/pantry-items/",
        json=payload,
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Ingredient does not exist"
    }

def test_get_pantry_items(client, db_session):
    user = User(
        email="pantry-list@example.com",
        full_name="Pantry List User",
    )
    ingredient = Ingredient(
        name="Rice",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=1000,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()

    response = client.get(
        f"/api/v1/pantry-items/?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()
    assert len(data) == 1
    assert data[0]["user_id"] == user.id
    assert data[0]["ingredient_id"] == ingredient.id
    assert data[0]["quantity"] == "1000.00"
    assert data[0]["ingredient"]["name"] == "Rice"

def test_get_pantry_items_with_nonexistent_user(client):
    response = client.get(
        "/api/v1/pantry-items/?user_id=999999"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "User does not exist"
    }


def test_get_pantry_item_by_id(client, db_session):
    user = User(
        email="single-item@example.com",
        full_name="Single Item User",
    )
    ingredient = Ingredient(
        name="Chicken",
        category="Meat",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.get(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()
    assert data["id"] == pantry_item.id
    assert data["user_id"] == user.id
    assert data["ingredient_id"] == ingredient.id
    assert data["quantity"] == "500.00"
    assert data["unit"] == "gram"
    assert data["ingredient"]["name"] == "Chicken"


def test_get_nonexistent_pantry_item(client):
    response = client.get(
        "/api/v1/pantry-items/999999?user_id=1"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Pantry item does not exist"
    }


def test_user_cannot_access_another_users_pantry_item(client, db_session):
    user_a = User(
        email="user-a@example.com",
        full_name="User A",
    )
    user_b = User(
        email="user-b@example.com",
        full_name="User B",
    )
    ingredient = Ingredient(
        name="Milk",
        category="Dairy",
        default_unit="liter",
    )

    db_session.add_all([user_a, user_b, ingredient])
    db_session.commit()
    db_session.refresh(user_a)
    db_session.refresh(user_b)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user_a.id,
        ingredient_id=ingredient.id,
        quantity=2,
        unit="liter",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.get(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user_b.id}"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Pantry item does not exist"
    }

def test_update_pantry_item_quantity(client, db_session):
    user = User(
        email="update-test@example.com",
        full_name="Update Test User",
    )
    ingredient = Ingredient(
        name="Flour",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"quantity": "750.00"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["id"] == pantry_item.id
    assert data["quantity"] == "750.00"
    assert data["unit"] == "gram"
    assert data["ingredient"]["name"] == "Flour"


def test_update_pantry_item_quantity(client, db_session):
    user = User(
        email="update-test@example.com",
        full_name="Update Test User",
    )
    ingredient = Ingredient(
        name="Flour",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"quantity": "750.00"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["id"] == pantry_item.id
    assert data["quantity"] == "750.00"
    assert data["unit"] == "gram"
    assert data["ingredient"]["name"] == "Flour"

def test_update_pantry_item_unit(client, db_session):
    user = User(
        email="unit-update@example.com",
        full_name="Unit Update User",
    )
    ingredient = Ingredient(
        name="Rice",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=1000,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"unit": "kilogram"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["quantity"] == "1000.00"
    assert data["unit"] == "kilogram"

def test_update_pantry_item_expiration_date(client, db_session):
    user = User(
        email="expiration-update@example.com",
        full_name="Expiration Update User",
    )
    ingredient = Ingredient(
        name="Milk",
        category="Dairy",
        default_unit="liter",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=2,
        unit="liter",
        expiration_date=date(2026, 12, 15),
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"expiration_date": "2026-12-20"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["expiration_date"] == "2026-12-20"
    assert data["quantity"] == "2.00"
    assert data["unit"] == "liter"


def test_clear_pantry_item_expiration_date(client, db_session):
    user = User(
        email="clear-expiration@example.com",
        full_name="Clear Expiration User",
    )
    ingredient = Ingredient(
        name="Yogurt",
        category="Dairy",
        default_unit="container",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=1,
        unit="container",
        expiration_date=date(2026, 12, 15),
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"expiration_date": None},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["expiration_date"] is None
    assert data["quantity"] == "1.00"
    assert data["unit"] == "container"


def test_update_pantry_item_with_empty_payload(client, db_session):
    user = User(
        email="empty-update@example.com",
        full_name="Empty Update User",
    )
    ingredient = Ingredient(
        name="Beans",
        category="Legume",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={},
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "At least one field must be provided"
    }


def test_update_pantry_item_with_zero_quantity(client, db_session):
    user = User(
        email="zero-quantity@example.com",
        full_name="Zero Quantity User",
    )
    ingredient = Ingredient(
        name="Oats",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"quantity": "0"},
    )

    assert response.status_code == 422


def test_update_pantry_item_with_negative_quantity(client, db_session):
    user = User(
        email="negative-quantity@example.com",
        full_name="Negative Quantity User",
    )
    ingredient = Ingredient(
        name="Lentils",
        category="Legume",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"quantity": "-100"},
    )

    assert response.status_code == 422


def test_update_pantry_item_with_null_quantity(client, db_session):
    user = User(
        email="null-quantity@example.com",
        full_name="Null Quantity User",
    )
    ingredient = Ingredient(
        name="Pasta",
        category="Grain",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"quantity": None},
    )

    assert response.status_code == 422


def test_update_pantry_item_with_null_unit(client, db_session):
    user = User(
        email="null-unit@example.com",
        full_name="Null Unit User",
    )
    ingredient = Ingredient(
        name="Sugar",
        category="Sweetener",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=500,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.patch(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}",
        json={"unit": None},
    )

    assert response.status_code == 422


def test_delete_pantry_item(client, db_session):
    user = User(
        email="delete-test@example.com",
        full_name="Delete Test User",
    )
    ingredient = Ingredient(
        name="Butter",
        category="Dairy",
        default_unit="gram",
    )

    db_session.add_all([user, ingredient])
    db_session.commit()
    db_session.refresh(user)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user.id,
        ingredient_id=ingredient.id,
        quantity=250,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.delete(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}"
    )

    assert response.status_code == 204

    # Verify that the record was actually deleted.
    get_response = client.get(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user.id}"
    )

    assert get_response.status_code == 404


def test_user_cannot_delete_another_users_pantry_item(client, db_session):
    user_a = User(
        email="delete-user-a@example.com",
        full_name="Delete User A",
    )
    user_b = User(
        email="delete-user-b@example.com",
        full_name="Delete User B",
    )
    ingredient = Ingredient(
        name="Cheese",
        category="Dairy",
        default_unit="gram",
    )

    db_session.add_all([user_a, user_b, ingredient])
    db_session.commit()
    db_session.refresh(user_a)
    db_session.refresh(user_b)
    db_session.refresh(ingredient)

    pantry_item = PantryItem(
        user_id=user_a.id,
        ingredient_id=ingredient.id,
        quantity=200,
        unit="gram",
    )

    db_session.add(pantry_item)
    db_session.commit()
    db_session.refresh(pantry_item)

    response = client.delete(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user_b.id}"
    )

    assert response.status_code == 404

    # Confirm User A's pantry item still exists.
    get_response = client.get(
        f"/api/v1/pantry-items/{pantry_item.id}?user_id={user_a.id}"
    )

    assert get_response.status_code == 200


def test_delete_nonexistent_pantry_item(client):
    response = client.delete(
        "/api/v1/pantry-items/999999?user_id=1"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Pantry item does not exist"
    }