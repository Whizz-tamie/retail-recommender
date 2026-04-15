# Retail Recommender

A lightweight retail recommendation service built with FastAPI, pandas, and NumPy. The project simulates retail activity, builds an item-to-item recommendation model from interaction data, and exposes recommendations through a simple HTTP API.

## Overview

This project demonstrates a practical recommendation workflow for an e-commerce setting:

- generate synthetic users, products, and interaction events
- weight customer behavior by intent (`view`, `click`, `purchase`)
- compute product-to-product similarity from co-occurrence patterns
- serve personalized recommendations through a FastAPI endpoint
- fall back to globally popular products for cold-start users

The result is a compact, test-covered foundational implementation that is easy to run locally and easy to extend.

## How It Works

### 1. Synthetic retail data

On application startup, the service creates:

- a user catalog with preferred shopping categories
- a product catalog with categories and prices
- an interaction log containing `view`, `click`, and `purchase` events

This logic lives in [src/data_gen.py](/Users/godblessjames/dev/retail-recommender/src/data_gen.py:6).

### 2. Weighted recommendation engine

The recommendation engine is implemented in [src/recommender.py](/Users/godblessjames/dev/retail-recommender/src/recommender.py:5).

Each interaction type contributes a different signal strength:

- `view = 1.0`
- `click = 3.0`
- `purchase = 10.0`

Using these weights, the engine builds:

- a popularity baseline for fallback recommendations
- a product similarity map based on weighted user co-occurrence

For an existing user, recommendations are generated from products related to their interaction history. For a new user with no history, the service returns the popularity baseline as a cold-start fallback.

### 3. API layer

The API is defined in [src/main.py](/Users/godblessjames/dev/retail-recommender/src/main.py:21). At startup, FastAPI initializes the synthetic store and recommendation engine before serving requests.

## Features

- FastAPI-based REST API
- weighted co-occurrence recommendation logic
- cold-start fallback for unknown users
- input validation for request parameters
- structured logging to `app.log`
- automated tests for data generation, engine logic, and API behavior

## Project Structure

```text
retail-recommender/
├── src/
│   ├── data_gen.py        # Synthetic data generation
│   ├── main.py            # FastAPI application
│   └── recommender.py     # Recommendation engine
├── tests/
│   ├── test_data_gen.py
│   ├── test_main.py
│   └── test_recommender.py
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.12+
- `uv` for environment and dependency management

## Installation

```bash
uv sync
```

This installs the application and development dependencies defined in `pyproject.toml`.

## Running the API

Start the development server with:

```bash
uv run uvicorn src.main:app --reload
```

Once the server is running, you can access:

- API root: `http://127.0.0.1:8000/`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Endpoints

### `GET /`

Health check endpoint.

Example response:

```json
{
  "status": "online",
  "engine_loaded": true
}
```

### `GET /recommend/{user_id}?k=5`

Returns up to `k` product recommendations for the provided user.

Parameters:

- `user_id`: user identifier
- `k`: number of recommendations to return, from `1` to `20`

Example request:

```bash
curl "http://127.0.0.1:8000/recommend/user_1?k=3"
```

Example personalized response:

```json
{
  "user_id": "user_1",
  "recommendations": ["product_8", "product_3", "product_21"],
  "count": 3,
  "status": "personalized"
}
```

Example cold-start response:

```json
{
  "user_id": "new_user_123",
  "recommendations": ["product_2", "product_14", "product_7"],
  "count": 3,
  "status": "cold_start"
}
```

## Testing

Run the full test suite with:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run pytest -q
```

The tests cover:

- synthetic data integrity
- recommendation ranking and fallback behavior
- API health, validation, and cold-start handling

## Design Notes

- The service keeps all generated data in memory for simplicity.
- Recommendations are computed from weighted item co-occurrence rather than a learned ML model, which keeps this version simple, explainable, and suitable as a baseline.
- The startup lifecycle precomputes recommendation artifacts so request handling stays simple and fast.
- Synthetic data makes the project self-contained and easy to demo without external databases.

## Future Improvements

- persist generated data or load from real datasets
- evolve the recommendation engine toward more advanced machine learning or deep learning approaches as the next stage beyond this baseline
- add user- and product-level metadata filters
- expose richer recommendation explanations
- introduce evaluation metrics such as precision or recall
- containerize the service for deployment

## License

This project currently does not declare a license.
