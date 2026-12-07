from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from agent.llm import LLMError
from agent.pipeline import answer_question
from rag.retriever import close_qdrant_client, load_records, search
from service.config import get_settings
from service.schemas import (
    AnswerInput,
    AnswerResponse,
    ClassifyResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from vision.clip_model import (
    ImageValidationError,
    VisionUnavailable,
    classify_image,
    decode_image,
)

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        close_qdrant_client()


app = FastAPI(
    title="WasteWise API",
    description="Evidence-grounded household waste sorting for Düsseldorf and Bonn.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _http_validation_error(exc: ValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.errors(include_url=False))


async def _parse_answer_request(request: Request) -> tuple[AnswerInput, bytes | None]:
    settings = get_settings()
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > settings.max_image_bytes * 2 + 65_536:
                raise HTTPException(status_code=413, detail="Request body exceeds the upload size limit.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc
    image_bytes: bytes | None = None
    try:
        if content_type == "application/json":
            payload: Any = await request.json()
            parsed = AnswerInput.model_validate(payload)
            if parsed.image_base64:
                try:
                    image_bytes = base64.b64decode(parsed.image_base64, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise HTTPException(status_code=422, detail="image_base64 is not valid base64.") from exc
                if len(image_bytes) > settings.max_image_bytes:
                    raise HTTPException(status_code=413, detail="Image exceeds the upload size limit.")
        elif content_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
            form = await request.form(
                max_files=1,
                max_fields=4,
                max_part_size=settings.max_image_bytes + 65_536,
            )
            fields = {
                "question": str(form.get("question", "")),
                "city": form.get("city"),
                "language": str(form.get("language", "auto")),
            }
            upload = form.get("image")
            if isinstance(upload, StarletteUploadFile):
                image_bytes = await upload.read(settings.max_image_bytes + 1)
                if len(image_bytes) > settings.max_image_bytes:
                    raise HTTPException(status_code=413, detail="Image exceeds the upload size limit.")
            parsed = AnswerInput.model_validate(fields)
        else:
            raise HTTPException(
                status_code=415,
                detail="Use application/json or multipart/form-data.",
            )
    except ValidationError as exc:
        raise _http_validation_error(exc) from exc
    if not parsed.question.strip() and not image_bytes:
        raise HTTPException(status_code=422, detail="Provide a question, an image, or both.")
    return parsed, image_bytes


@app.get("/health")
def health() -> dict[str, Any]:
    records = load_records()
    settings = get_settings()
    return {
        "status": "ok",
        "service": "wastewise",
        "knowledge_records": len(records),
        "retrieval_mode": (
            "qdrant_hybrid"
            if settings.qdrant_url or settings.qdrant_local
            else "local_lexical"
        ),
        "gemini_enabled": bool(settings.answer_use_gemini and settings.gemini_api_key),
    }


@app.post("/classify", response_model=ClassifyResponse)
async def classify(image: UploadFile = File(...)) -> dict[str, Any]:
    settings = get_settings()
    data = await image.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds the upload size limit.")
    try:
        decode_image(data, settings.max_image_bytes)
        candidates = await asyncio.to_thread(classify_image, data)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VisionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "model": settings.clip_model,
        "candidates": candidates,
        "note": (
            "Scores are normalized cosine similarities for ranking, not calibrated confidence. "
            "Visual candidates support city-filtered retrieval; they do not establish a route."
        ),
    }


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RetrieveRequest) -> RetrieveResponse:
    try:
        hits = search(payload.query, payload.city, payload.limit)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RetrieveResponse(
        city=payload.city,
        query=payload.query,
        results=[
            {
                "record": hit["record"].model_dump(mode="json"),
                "score": hit["score"],
                "rank": hit["rank"],
            }
            for hit in hits
        ],
    )


@app.post(
    "/answer",
    response_model=AnswerResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "required": ["city"],
                        "properties": {
                            "question": {"type": "string", "maxLength": 1000},
                            "city": {"type": "string", "enum": ["duesseldorf", "bonn"]},
                            "language": {"type": "string", "enum": ["auto", "de", "en", "tr"]},
                            "image_base64": {"type": "string"},
                        },
                    }
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["city"],
                        "properties": {
                            "question": {"type": "string", "maxLength": 1000},
                            "city": {"type": "string", "enum": ["duesseldorf", "bonn"]},
                            "language": {"type": "string", "enum": ["auto", "de", "en", "tr"]},
                            "image": {"type": "string", "format": "binary"},
                        },
                    }
                },
            },
        }
    },
)
async def answer(request: Request) -> AnswerResponse:
    payload, image_bytes = await _parse_answer_request(request)
    candidates = None
    if image_bytes:
        try:
            candidates = await asyncio.to_thread(classify_image, image_bytes)
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VisionUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        result = await answer_question(
            question=payload.question,
            city=payload.city,
            language=payload.language,
            image_candidates=candidates,
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AnswerResponse.model_validate(result)

