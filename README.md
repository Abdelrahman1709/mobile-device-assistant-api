# Mobile Device Assistant API

FastAPI service with two endpoints:
- `POST /extract`: Extracts structured mobile device specs (`brand`, `model`, `specs`, `release_year`, `price_tier`) using an LLM, Pydantic validation (with up to 2 retries), and prompt-injection protection.
- `POST /search`: Searches the sample device catalog using BM25 + dense embeddings (`BAAI/bge-small-en-v1.5`) fused with Reciprocal Rank Fusion (RRF).

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and add your API key:
```env
OPENAI_API_KEY=your_openai_api_key_here
MODEL_NAME=gpt-4o-mini
```

## Run

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to test both endpoints.

## Examples

Extract specs:
```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Samsung Galaxy S24 Ultra, flagship from 2024, 6.8 inch AMOLED, 5000 mAh battery, 200MP camera"}'
```

Search devices:
```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"q": "best phone for low light photography"}'
```
