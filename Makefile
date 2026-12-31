.PHONY: install dev test lint build up down logs purge

install:
	uv venv --python 3.12 && uv pip install -e ".[dev]" && npm --prefix frontend ci

dev:            ## API on :8000 (run `npm --prefix frontend run dev` for the UI on :5173)
	.venv/bin/uvicorn docintel.api.main:app --reload --port 8000

test:
	.venv/bin/pytest tests
	npm --prefix frontend test

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
	npm --prefix frontend run typecheck

build:
	npm --prefix frontend run build

up:             ## API + UI: http://localhost:3000
	docker compose up -d --build

down:
	docker compose down -v

logs:
	docker compose logs -f api

purge:          ## delete documents past their retention date
	.venv/bin/docintel purge
