from datetime import date

from backend.models.user import User
from backend.models.ingredient import Ingredient

from backend.models.meal_plan import MealPlan
from backend.models.meal_plan_entry import MealPlanEntry

def create_user_and_ingredients(db_session):
    user = User(
        email="recipe_test@example.com",
        full_name="Recipe Test User",
    )

    db_session.add(user)
    db_session.flush()

    ingredient1 = Ingredient(
        name="Chicken Breast",
        category="Meat",
        default_unit="gram",
    )

    ingredient2 = Ingredient(
        name="Broccoli",
        category="Vegetable",
        default_unit="gram",
    )

    db_session.add_all([ingredient1, ingredient2])
    db_session.flush()

    return user, ingredient1, ingredient2


def test_create_recipe(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "source": "user",
        "title": "Chicken and Broccoli",
        "description": "A simple high-protein meal.",
        "instructions": [
            "Cut the chicken into pieces.",
            "Cook the chicken.",
            "Add broccoli and cook until tender.",
        ],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["user_id"] == user.id
    assert data["source"] == "user"
    assert data["title"] == "Chicken and Broccoli"
    assert data["servings"] == 2
    assert len(data["ingredients"]) == 2
    assert data["ingredients"][0]["ingredient"]["name"] == "Chicken Breast"
    assert data["ingredients"][1]["ingredient"]["name"] == "Broccoli"


def test_get_recipes(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": [
            "Cook chicken.",
            "Add broccoli.",
        ],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    client.post("/api/v1/recipes/", json=payload)

    response = client.get(
        f"/api/v1/recipes/?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["title"] == "Chicken and Broccoli"
    assert data[0]["user_id"] == user.id
    assert len(data[0]["ingredients"]) == 2


def test_get_recipe_by_id(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": [
            "Cook chicken.",
            "Add broccoli.",
        ],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == recipe_id
    assert data["user_id"] == user.id
    assert data["title"] == "Chicken and Broccoli"
    assert len(data["ingredients"]) == 2


def test_get_nonexistent_recipe(client):
    response = client.get(
        "/api/v1/recipes/999999?user_id=1"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Recipe does not exist"
    }


def test_user_cannot_access_another_users_recipe(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    another_user = User(
        email="another_user@example.com",
        full_name="Another User",
    )

    db_session.add(another_user)
    db_session.flush()

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken.", "Add broccoli."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/recipes/{recipe_id}?user_id={another_user.id}"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Recipe does not exist"
    }


def test_update_recipe(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken.", "Add broccoli."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    update_payload = {
        "title": "Updated Chicken and Broccoli",
        "servings": 4,
    }

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["title"] == "Updated Chicken and Broccoli"
    assert data["servings"] == 4
    assert data["prep_time_minutes"] == 10
    assert len(data["ingredients"]) == 2


def test_update_recipe_with_empty_payload(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json={},
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "At least one field must be provided"
    }


def test_update_recipe_rejects_null_title(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json={"title": None},
    )

    assert response.status_code == 422


def test_update_recipe_clears_description(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "description": "A healthy meal.",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post(
        "/api/v1/recipes/",
        json=payload,
    )

    recipe_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json={"description": None},
    )

    assert response.status_code == 200
    assert response.json()["description"] is None


def test_replace_recipe_ingredients(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
            {
                "ingredient_id": ingredient2.id,
                "quantity": 150,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    update_payload = {
        "ingredients": [
            {
                "ingredient_id": ingredient2.id,
                "quantity": 200,
                "unit": "gram",
            }
        ]
    }

    response = client.put(
        f"/api/v1/recipes/{recipe_id}/ingredients?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 200

    data = response.json()
    assert len(data["ingredients"]) == 1
    assert data["ingredients"][0]["ingredient_id"] == ingredient2.id
    assert data["ingredients"][0]["quantity"] == "200.00"


def test_replace_recipe_ingredients_with_invalid_ingredient(
    client, db_session
):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    update_payload = {
        "ingredients": [
            {
                "ingredient_id": 999999,
                "quantity": 200,
                "unit": "gram",
            }
        ]
    }

    response = client.put(
        f"/api/v1/recipes/{recipe_id}/ingredients?user_id={user.id}",
        json=update_payload,
    )

    assert response.status_code == 404
    assert response.json() == { "detail": f"Ingredient 999999 does not exist"}

    # Confirm the original ingredient association remains unchanged.
    get_response = client.get(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert len(get_response.json()["ingredients"]) == 1
    assert get_response.json()["ingredients"][0]["ingredient_id"] == ingredient1.id


def test_delete_recipe(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    response = client.delete(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert response.status_code == 204

    get_response = client.get(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert get_response.status_code == 404


def test_delete_recipe_used_in_meal_plan(client, db_session):
    user, ingredient1, ingredient2 = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken and Broccoli",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            },
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    meal_plan = MealPlan(
        user_id=user.id,
        name="Weekly Meal Plan",
        start_date=date(2026, 12, 12),
        end_date=date(2026, 12, 18),
    )

    db_session.add(meal_plan)
    db_session.flush()

    meal_plan_entry = MealPlanEntry(
        meal_plan_id=meal_plan.id,
        recipe_id=recipe_id,
        scheduled_date=date(2026, 12, 12),
        meal_type="lunch",
        servings=2,
    )

    db_session.add(meal_plan_entry)
    db_session.commit()

    response = client.delete(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Recipe is currently used in a meal plan and cannot be deleted"
    }

    # Verify the recipe still exists.
    get_response = client.get(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}"
    )

    assert get_response.status_code == 200
    assert get_response.json()["id"] == recipe_id



def test_create_recipe_rejects_blank_title(client, db_session):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    response = client.post("/api/v1/recipes/", json=payload)

    assert response.status_code == 422


def test_create_recipe_rejects_whitespace_title(client, db_session):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "   ",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    response = client.post("/api/v1/recipes/", json=payload)

    assert response.status_code == 422


def test_create_recipe_rejects_blank_instruction(client, db_session):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken Recipe",
        "instructions": ["Cook chicken.", "   "],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    response = client.post("/api/v1/recipes/", json=payload)

    assert response.status_code == 422



def test_update_recipe_rejects_blank_title(client, db_session):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken Recipe",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json={"title": "   "},
    )

    assert response.status_code == 422


def test_update_recipe_rejects_blank_instruction(client, db_session):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "Chicken Recipe",
        "instructions": ["Cook chicken."],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    create_response = client.post("/api/v1/recipes/", json=payload)
    recipe_id = create_response.json()["id"]

    response = client.patch(
        f"/api/v1/recipes/{recipe_id}?user_id={user.id}",
        json={"instructions": ["Cook chicken.", "   "]},
    )

    assert response.status_code == 422



def test_create_recipe_strips_title_and_instruction_whitespace(
    client, db_session
):
    user, ingredient1, _ = create_user_and_ingredients(db_session)

    payload = {
        "user_id": user.id,
        "title": "  Chicken Recipe  ",
        "instructions": ["  Cook chicken.  "],
        "prep_time_minutes": 10,
        "cook_time_minutes": 20,
        "servings": 2,
        "ingredients": [
            {
                "ingredient_id": ingredient1.id,
                "quantity": 250,
                "unit": "gram",
            }
        ],
    }

    response = client.post("/api/v1/recipes/", json=payload)

    assert response.status_code == 201

    data = response.json()
    assert data["title"] == "Chicken Recipe"
    assert data["instructions"] == ["Cook chicken."]
