
from fastapi import FastAPI
from fastapi import Depends
from sqlalchemy import text
from sqlalchemy.orm import Session
from fastapi.middleware.cors import CORSMiddleware

from backend.routers.ingredient import router as ingredient_router
from backend.routers.pantry_item import router as pantry_item_router
from backend.routers.recipe import router as recipe_router
from backend.routers.meal_plan import router as meal_plan_router
from backend.routers import grocery_list

from backend.database.session import get_db

app = FastAPI(
    title="PantryPilot AI",
    description="AI-powered meal planning and grocery optimization API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingredient_router)
app.include_router(pantry_item_router)
app.include_router(recipe_router)
app.include_router(meal_plan_router)
app.include_router(grocery_list.router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to PantryPilot AI API",
        "version": "0.1.0",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "application": "PantryPilot AI",
    }

@app.get("/health/database")
async def database_health(db: Session = Depends(get_db)):
    result = db.execute(text("SELECT 1")).scalar_one()

    return {
        "database": "connected",
        "result": result,
    }