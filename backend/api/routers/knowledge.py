"""Uploaded documents (semantic search) and datasets (Python analysis)."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse

from backend.agent.runtime.services import get_services
from backend.documents.store import MAX_UPLOAD_BYTES, DocumentError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("")
def list_documents(kind: Optional[str] = Query(None, pattern="^(document|dataset)$")):
    return {"documents": get_services().documents.list(kind)}


@router.post("", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    """Upload .txt/.md/.pdf (indexed for search) or .csv (dataset for the Python tool)."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    services = await asyncio.to_thread(get_services)
    try:
        record = await asyncio.to_thread(services.documents.ingest, file.filename or "upload", data)
    except DocumentError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    return record


@router.delete("/{document_id}")
def delete_document(document_id: str):
    if not get_services().documents.delete(document_id):
        return JSONResponse(status_code=404, content={"error": "Document not found"})
    return {"deleted": document_id}


@router.get("/search")
def search_documents(q: str = Query(..., min_length=2, max_length=500), top_k: int = Query(4, ge=1, le=10)):
    return {"query": q, "matches": get_services().documents.search(q, top_k=top_k)}
