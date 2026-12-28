# PantryPilot AI

AI-powered meal planning and grocery optimization platform.

PantryPilot AI aims to simplify meal preparation by combining intelligent recipe generation, pantry inventory management, grocery list automation, and local grocery price comparison.

## Project Vision

Users will be able to:

- Generate personalized multi-day meal plans.
- Manage pantry inventory and expiration dates.
- Identify food ingredients from pantry and refrigerator images.
- Generate consolidated grocery lists based on meal plans and available inventory.
- Compare grocery prices across local stores.
- Optimize shopping recommendations based on price and convenience.

## Architecture

The application uses a decoupled frontend and backend architecture.

```text
Next.js Frontend
       |
       | HTTP / REST API
       v
FastAPI Backend
       |
       +---- SQLAlchemy ORM
       |          |
       |          v
       |      PostgreSQL
       |
       +---- OpenAI API (planned)
       |
       +---- AI Agent Workflows (planned)
       |
       +---- MCP Integrations (planned)
       |
       +---- RAG / Vector Database (planned)
       |
       +---- MLflow GenAI Observability (planned)
```

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Backend | Python, FastAPI |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Database migrations | Alembic |
| Dependency management | uv |
| Containerization | Docker |
| Testing | pytest |
| AI integration | OpenAI SDK (planned) |
| Agent orchestration | LangGraph (planned) |
| Agent integrations | MCP (planned) |
| LLMOps | MLflow GenAI (planned) |

## Project Structure

```text
pantrypilot-ai/
├── backend/
│   ├── migrations/
│   ├── src/backend/
│   │   ├── database/
│   │   ├── models/
│   │   ├── services/
│   │   └── main.py
│   ├── tests/
│   ├── alembic.ini
│   ├── pyproject.toml
│   └── uv.lock
├── frontend/
│   └── frontend/
├── infrastructure/
│   └── docker-compose.yml
├── .gitignore
└── README.md
```

## Local Development Setup

### Prerequisites

- Python 3.13+
- uv
- Node.js and npm
- Docker Desktop

### 1. Start PostgreSQL

From the project root:

```bash
docker compose -f infrastructure/docker-compose.yml up -d
```

Create `infrastructure/.env` using `infrastructure/.env.example` as a template.

### 2. Start the backend

```bash
cd backend
uv sync
```

Create `backend/.env` and configure:

```dotenv
DATABASE_URL=postgresql+psycopg://pantry:YOUR_PASSWORD@localhost:5433/pantrypilot
```

Apply migrations:

```bash
uv run alembic upgrade head
```

Start FastAPI:

```bash
uv run uvicorn backend.main:app --reload
```

Backend documentation:

http://localhost:8000/docs

### 3. Start the frontend

In a separate terminal:

```bash
cd frontend/frontend
npm install
```

Create `.env.local`:

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Start Next.js:

```bash
npm run dev
```

Frontend:

http://localhost:3000

### 4. Run backend tests

From the backend directory:

```bash
uv run pytest
```

## Current Development Status

- [x] Development environment
- [x] FastAPI backend foundation
- [x] Next.js frontend foundation
- [x] PostgreSQL integration
- [x] SQLAlchemy ORM models
- [x] Alembic database migrations
- [x] Frontend/backend communication
- [x] Initial automated API tests
- [ ] User authentication
- [ ] Pantry inventory management
- [ ] AI-powered meal planning
- [ ] Image-based food recognition
- [ ] Grocery list generation
- [ ] Grocery price comparison
- [ ] Multi-agent workflows
- [ ] MCP integrations
- [ ] RAG implementation
- [ ] MLflow GenAI tracing and evaluation

## Development Philosophy

The project emphasizes:

- Secure handling of user data and API credentials.
- Deterministic business logic for inventory, quantities, and pricing.
- Structured LLM outputs and validation.
- Human verification of AI-generated food inventory detections.
- Automated testing and continuous improvement.
- Observable and evaluable AI workflows.

## Technical Articles

- [Beyond Keyword Matching: How Vector Embeddings Help Find the Right Grocery Ingredients](https://medium.com/@amhangeleta/beyond-keyword-matching-how-vector-embeddings-help-find-the-right-grocery-ingredients-aea703cba051)

## License

License not yet selected.


