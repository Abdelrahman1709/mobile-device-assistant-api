from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.extraction import extract_device, has_prompt_injection
from app.services.search import hybrid_search

load_dotenv()

app = FastAPI(title="Mobile Device Assistant API")


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    if has_prompt_injection(text):
        raise HTTPException(status_code=400, detail="Prompt injection detected.")

    try:
        device = extract_device(text)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return ExtractResponse(**device.model_dump())


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    query = request.q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    results = hybrid_search(query)
    return SearchResponse(
        results=[SearchResult(document=doc, score=score) for doc, score in results]
    )
