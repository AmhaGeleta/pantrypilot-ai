
def test_create_ingredient(client):
    payload = {
        "name": "Chicken Breast",
        "category": "Meat",
        "default_unit": "gram",
    }

    response = client.post("/api/v1/ingredients/", json=payload)

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["name"] == "Chicken Breast"
    assert data["category"] == "Meat"
    assert data["default_unit"] == "gram"
    assert "created_at" in data


def test_get_ingredients(client):
    payload = {
        "name": "Broccoli",
        "category": "Vegetable",
        "default_unit": "gram",
    }

    client.post("/api/v1/ingredients/", json=payload)

    response = client.get("/api/v1/ingredients/")

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 1
    assert data[0]["name"] == "Broccoli"


def test_get_ingredient_by_id(client):
    payload = {
        "name": "Brown Rice",
        "category": "Grain",
        "default_unit": "gram",
    }

    create_response = client.post(
        "/api/v1/ingredients/",
        json=payload,
    )

    ingredient_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/ingredients/{ingredient_id}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == ingredient_id
    assert response.json()["name"] == "Brown Rice"


def test_get_nonexistent_ingredient(client):
    response = client.get("/api/v1/ingredients/999999")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Ingredient not found"
    }


def test_create_ingredient_with_invalid_data(client):
    payload = {
        "name": "",
        "category": "Vegetable",
        "default_unit": "gram",
    }

    response = client.post(
        "/api/v1/ingredients/",
        json=payload,
    )

    assert response.status_code == 422

def test_create_duplicate_ingredient(client):
    payload = {
        "name": "Chicken Breast",
        "category": "Meat",
        "default_unit": "gram",
    }

    first_response = client.post(
        "/api/v1/ingredients/",
        json=payload,
    )

    second_response = client.post(
        "/api/v1/ingredients/",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409
    assert second_response.json() == {
        "detail": "Ingredient already exists"
    }