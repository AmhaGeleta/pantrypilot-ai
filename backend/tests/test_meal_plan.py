
from datetime import date

from backend.models.user import User
from backend.models.ingredient import Ingredient
from backend.models.grocery_list import GroceryList


def create_user_ingredient_and_recipe(client, db_session):
    user = User(
        email="meal_plan_test@example.com",
        full_name="Meal Plan Test User",
    )

    db_session.add(user)
    db_session.flush()

    ingredient = Ingredient(
        name="Chicken Breast",
        category="Meat",
        default_unit="gram",
    )

    db_session.add(ingredient)
    db_session.flush()

    recipe_payload = {
        "user_id": user.id,
        "source": "user",
        "title": "Chicken Recipe",
        "description": "Simple chicken recipe.",
        "instructions": [
            "Cut the chicken.",
            "Cook the chicken.",
        ],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    recipe_response = client.post(
        "/api/v1/recipes/",
        json=recipe_payload,
    )

    assert recipe_response.status_code == 201

    recipe = recipe_response.json()

    return user, ingredient, recipe


def test_create_meal_plan(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["name"] == "Weekly Meal Plan"
    assert data["start_date"] == "2026-12-14"
    assert data["end_date"] == "2026-12-20"
    assert data["entries"] == []


def test_get_meal_plans(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    response = client.get(
        f"/api/v1/meal-plans/?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["user_id"] == user.id
    assert data[0]["name"] == "Weekly Meal Plan"
    assert data[0]["start_date"] == "2026-12-14"
    assert data[0]["end_date"] == "2026-12-20"
    assert data[0]["entries"] == []


def test_get_meal_plan_by_id(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == meal_plan_id
    assert data["user_id"] == user.id
    assert data["name"] == "Weekly Meal Plan"
    assert data["start_date"] == "2026-12-14"
    assert data["end_date"] == "2026-12-20"
    assert data["entries"] == []


def test_get_meal_plan_not_found(client, db_session):
    user = User(
        email="missing_meal_plan@example.com",
        full_name="Missing Meal Plan User",
    )

    db_session.add(user)
    db_session.flush()

    response = client.get(
        f"/api/v1/meal-plans/999?user_id={user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_get_meal_plan_by_different_user_returns_not_found(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_user@example.com",
        full_name="Another User",
    )

    db_session.add(another_user)
    db_session.flush()

    payload = {
        "user_id": user.id,
        "name": "Private Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={another_user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_update_meal_plan(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    update_payload = {
        "name": "Updated Weekly Meal Plan",
        "end_date": "2026-12-21",
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == meal_plan_id
    assert data["user_id"] == user.id
    assert data["name"] == "Updated Weekly Meal Plan"
    assert data["start_date"] == "2026-12-14"
    assert data["end_date"] == "2026-12-21"
    assert data["entries"] == []


def test_update_meal_plan_with_invalid_date_range(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}",
        json={"end_date": "2026-12-10"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "End date cannot precede start date"
    )


def test_update_meal_plan_not_found(client, db_session):
    user = User(
        email="update_missing@example.com",
        full_name="Update Missing User",
    )

    db_session.add(user)
    db_session.flush()

    response = client.patch(
        f"/api/v1/meal-plans/999?user_id={user.id}",
        json={"name": "Updated Meal Plan"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_update_meal_plan_by_different_user_returns_not_found(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_update_user@example.com",
        full_name="Another Update User",
    )

    db_session.add(another_user)
    db_session.flush()

    payload = {
        "user_id": user.id,
        "name": "Private Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={another_user.id}",
        json={"name": "Unauthorized Update"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"

def test_delete_meal_plan(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}"
    )

    assert response.status_code == 204

    get_response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}"
    )

    assert get_response.status_code == 404


def test_delete_meal_plan_not_found(client, db_session):
    user = User(
        email="delete_missing@example.com",
        full_name="Delete Missing User",
    )

    db_session.add(user)
    db_session.flush()

    response = client.delete(
        f"/api/v1/meal-plans/999?user_id={user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_delete_meal_plan_by_different_user_returns_not_found(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_delete_user@example.com",
        full_name="Another Delete User",
    )

    db_session.add(another_user)
    db_session.flush()

    payload = {
        "user_id": user.id,
        "name": "Private Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    create_response = client.post(
        "/api/v1/meal-plans/",
        json=payload,
    )

    assert create_response.status_code == 201

    meal_plan_id = create_response.json()["id"]

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={another_user.id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"

    # Verify the original owner's meal plan still exists.
    get_response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}"
    )

    assert get_response.status_code == 200


def test_add_meal_plan_entry(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["name"] == "Weekly Meal Plan"
    assert len(data["entries"]) == 1

    entry = data["entries"][0]

    assert entry["recipe_id"] == recipe["id"]
    assert entry["scheduled_date"] == "2026-12-15"
    assert entry["meal_type"] == "lunch"
    assert entry["servings"] == 2
    assert entry["recipe"]["title"] == "Chicken Recipe"

def test_add_meal_plan_entry_outside_date_range(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-21",
        "meal_type": "lunch",
        "servings": 2,
    }

    response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Scheduled date must fall within the meal plan date range"
    )


def test_add_meal_plan_entry_with_nonexistent_recipe(
    client,
    db_session,
):
    user = User(
        email="missing_recipe_user@example.com",
        full_name="Missing Recipe User",
    )

    db_session.add(user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": 999,
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe does not exist or does not belong to this user"


def test_add_meal_plan_entry_with_another_users_recipe(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_recipe_owner@example.com",
        full_name="Another Recipe Owner",
    )

    db_session.add(another_user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={another_user.id}",
        json=entry_payload,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_get_meal_plan_entries(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
    )

    assert response.status_code == 200

    entries = response.json()

    assert len(entries) == 1
    assert entries[0]["recipe"]["id"] == recipe["id"]
    assert entries[0]["meal_type"] == "lunch"
    assert entries[0]["servings"] == 2
    assert entries[0]["recipe"]["title"] == "Chicken Recipe"


def test_get_meal_plan_entries_not_found(client, db_session):
    user = User(
        email="missing_entries_user@example.com",
        full_name="Missing Entries User",
    )

    db_session.add(user)
    db_session.flush()

    response = client.get(
        f"/api/v1/meal-plans/999/entries?user_id={user.id}",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_get_meal_plan_entries_by_different_user_returns_not_found(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_entries_user@example.com",
        full_name="Another Entries User",
    )

    db_session.add(another_user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={another_user.id}",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_update_meal_plan_entry(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    update_payload = {
        "meal_type": "dinner",
        "servings": 4,
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 200

    updated_entry = next(
        entry
        for entry in response.json()["entries"]
        if entry["id"] == entry_id
    )

    assert updated_entry["meal_type"] == "dinner"
    assert updated_entry["servings"] == 4


def test_update_meal_plan_entry_with_date_outside_range(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    update_payload = {
        "scheduled_date": "2026-12-21",
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Scheduled date must fall within the meal plan date range"
    )


def test_update_meal_plan_entry_not_found(client, db_session):
    user = User(
        email="missing_entry_user@example.com",
        full_name="Missing Entry User",
    )

    db_session.add(user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/999?user_id={user.id}",
        json={"servings": 4},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan entry does not exist"


def test_update_meal_plan_entry_from_another_meal_plan(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    first_plan_payload = {
        "user_id": user.id,
        "name": "First Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    second_plan_payload = {
        "user_id": user.id,
        "name": "Second Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    first_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=first_plan_payload,
    )

    second_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=second_plan_payload,
    )

    assert first_plan_response.status_code == 201
    assert second_plan_response.status_code == 201

    first_plan_id = first_plan_response.json()["id"]
    second_plan_id = second_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{first_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{second_plan_id}/entries/{entry_id}?user_id={user.id}",
        json={"servings": 4},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan entry does not exist"

def test_update_meal_plan_entry_with_another_users_recipe(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_recipe_user@example.com",
        full_name="Another Recipe User",
    )

    db_session.add(another_user)
    db_session.flush()

    another_ingredient = Ingredient(
        name="Beef",
        category="Meat",
        default_unit="gram",
    )

    db_session.add(another_ingredient)
    db_session.flush()

    another_recipe_payload = {
        "user_id": another_user.id,
        "source": "user",
        "title": "Beef Recipe",
        "description": "Simple beef recipe.",
        "instructions": ["Cook the beef."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 30,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": another_ingredient.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    another_recipe_response = client.post(
        "/api/v1/recipes/",
        json=another_recipe_payload,
    )

    assert another_recipe_response.status_code == 201

    another_recipe_id = another_recipe_response.json()["id"]

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json={"recipe_id": another_recipe_id},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe does not exist"


def test_update_meal_plan_entry_with_another_users_recipe(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_recipe_user@example.com",
        full_name="Another Recipe User",
    )

    db_session.add(another_user)
    db_session.flush()

    another_ingredient = Ingredient(
        name="Beef",
        category="Meat",
        default_unit="gram",
    )

    db_session.add(another_ingredient)
    db_session.flush()

    another_recipe_payload = {
        "user_id": another_user.id,
        "source": "user",
        "title": "Beef Recipe",
        "description": "Simple beef recipe.",
        "instructions": ["Cook the beef."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 30,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": another_ingredient.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    another_recipe_response = client.post(
        "/api/v1/recipes/",
        json=another_recipe_payload,
    )

    assert another_recipe_response.status_code == 201

    another_recipe_id = another_recipe_response.json()["id"]

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json={"recipe_id": another_recipe_id},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe does not exist or does not belong to this user"


def test_delete_meal_plan_entry(client, db_session):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["entries"][0]["id"]

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
    )

    assert response.status_code == 204

    # Verify the meal plan still exists.
    meal_plan_response = client.get(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}",
    )

    assert meal_plan_response.status_code == 200
    assert meal_plan_response.json()["id"] == meal_plan_id
    assert meal_plan_response.json()["entries"] == []

def test_delete_meal_plan_entry_not_found(client, db_session):
    user = User(
        email="delete_missing_entry@example.com",
        full_name="Delete Missing Entry User",
    )

    db_session.add(user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/999?user_id={user.id}",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan entry does not exist"


def test_delete_meal_plan_entry_by_different_user_returns_not_found(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    another_user = User(
        email="another_delete_user@example.com",
        full_name="Another Delete User",
    )

    db_session.add(another_user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["id"]

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={another_user.id}",
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Meal plan does not exist"


def test_update_meal_plan_entry_with_nonexistent_recipe(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["id"]

    update_payload = {
        "recipe_id": 999,
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe does not exist or does not belong to this user"


def test_update_meal_plan_entry_with_invalid_meal_type(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["id"]

    update_payload = {
        "meal_type": "brunch",
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 422


def test_update_meal_plan_entry_with_invalid_servings(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["id"]

    update_payload = {
        "servings": 0,
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 422


def test_update_meal_plan_entry_with_empty_payload(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-15",
        "meal_type": "lunch",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    entry_id = add_entry_response.json()["id"]

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}/entries/{entry_id}?user_id={user.id}",
        json={},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "At least one field must be provided"


def test_update_meal_plan_with_entries_outside_new_date_range(
    client,
    db_session,
):
    user, ingredient, recipe = create_user_ingredient_and_recipe(
        client,
        db_session,
    )

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    entry_payload = {
        "recipe_id": recipe["id"],
        "scheduled_date": "2026-12-18",
        "meal_type": "dinner",
        "servings": 2,
    }

    add_entry_response = client.post(
        f"/api/v1/meal-plans/{meal_plan_id}/entries?user_id={user.id}",
        json=entry_payload,
    )

    assert add_entry_response.status_code == 201

    update_payload = {
        "end_date": "2026-12-16",
    }

    response = client.patch(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Updated date range would exclude an existing meal plan entry"
    )


def test_delete_meal_plan_preserves_grocery_list(
    client,
    db_session,
):
    user = User(
        email="grocery_list_test@example.com",
        full_name="Grocery List Test User",
    )

    db_session.add(user)
    db_session.flush()

    meal_plan_payload = {
        "user_id": user.id,
        "name": "Weekly Meal Plan",
        "start_date": "2026-12-14",
        "end_date": "2026-12-20",
    }

    meal_plan_response = client.post(
        "/api/v1/meal-plans/",
        json=meal_plan_payload,
    )

    assert meal_plan_response.status_code == 201

    meal_plan_id = meal_plan_response.json()["id"]

    grocery_list = GroceryList(
        user_id=user.id,
        meal_plan_id=meal_plan_id,
        name="Weekly Grocery List",
    )

    db_session.add(grocery_list)
    db_session.flush()

    grocery_list_id = grocery_list.id

    response = client.delete(
        f"/api/v1/meal-plans/{meal_plan_id}?user_id={user.id}",
    )

    assert response.status_code == 204

    db_session.expire_all()

    preserved_grocery_list = db_session.get(
        GroceryList,
        grocery_list_id,
    )

    assert preserved_grocery_list is not None
    assert preserved_grocery_list.meal_plan_id is None