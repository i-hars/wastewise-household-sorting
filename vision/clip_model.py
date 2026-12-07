from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from threading import Lock
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from service.config import get_settings

_CANDIDATES = (
    ("battery", "a household battery or rechargeable battery"),
    ("electrical", "a small electrical appliance or electronic device"),
    ("glass_packaging", "a glass bottle or glass jar used as packaging"),
    ("packaging", "an empty plastic or metal packaging container"),
    ("paper_cardboard", "paper, cardboard, or a newspaper"),
    ("organic", "food scraps or fruit peel"),
    ("textiles", "clothing or shoes"),
    ("bulky", "a bulky household furniture item"),
    ("unknown", "an unknown household waste item"),
)
_MODEL_LOCK = Lock()
_INFERENCE_LOCK = Lock()
_LOADED_MODEL_KEY: tuple[str, str] | None = None
_LOADED_MODEL: tuple[Any, Any, Any, str] | None = None


_TEXT_INPUT_KEYS = ("input_ids", "attention_mask", "position_ids")


def _move_inputs(inputs: Any, keys: tuple[str, ...], device: str) -> dict[str, Any]:
    return {
        key: inputs[key].to(device)
        for key in keys
        if key in inputs
    }


def _labels(candidates: Sequence[tuple[str, str]]) -> list[str]:
    return [f"a photo of {description}" for _, description in candidates]


def _load_clip(model_name: str, revision: str) -> tuple[Any, Any, Any, str]:
    global _LOADED_MODEL_KEY, _LOADED_MODEL
    model_key = (model_name, revision)
    with _MODEL_LOCK:
        if _LOADED_MODEL is not None and _LOADED_MODEL_KEY == model_key:
            return _LOADED_MODEL
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise VisionUnavailable(
                "CLIP is optional and not installed. Install with `pip install -e .[vision]`."
            ) from exc
        try:
            processor = AutoProcessor.from_pretrained(model_name, revision=revision)
            model = AutoModel.from_pretrained(model_name, revision=revision)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            model.eval()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            AttributeError,
            TypeError,
        ) as exc:
            raise VisionUnavailable(
                "The configured image-text model could not be loaded. Check model access, "
                "license terms, and the Hugging Face cache."
            ) from exc
        _LOADED_MODEL_KEY = model_key
        _LOADED_MODEL = (torch, processor, model, device)
        return _LOADED_MODEL


class ImageValidationError(ValueError):
    pass


class VisionUnavailable(RuntimeError):
    pass


def decode_image(data: bytes, max_bytes: int) -> Image.Image:
    if not data:
        raise ImageValidationError("The uploaded image is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"Image exceeds the {max_bytes}-byte upload limit.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageValidationError("Only JPEG, PNG, and WebP images are supported.")
            if image.width * image.height > 40_000_000:
                raise ImageValidationError("Image dimensions exceed the supported 40-megapixel limit.")
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1024, 1024))
            return image.copy()
    except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ImageValidationError("The uploaded file is not a valid image.") from exc
    except OSError as exc:
        raise ImageValidationError("The uploaded image could not be decoded.") from exc


def rank_image_candidates(
    data: bytes,
    candidates: Sequence[tuple[str, str]],
    *,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    if not candidates:
        raise ValueError("At least one image-text candidate is required.")
    if len({category for category, _ in candidates}) != len(candidates):
        raise ValueError("Image-text candidate categories must be unique.")
    settings = get_settings()
    image = decode_image(data, settings.max_image_bytes)
    torch, processor, model, device = _load_clip(settings.clip_model, settings.clip_revision)
    inputs = processor(
        text=_labels(candidates),
        images=image,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )
    model_inputs = _move_inputs(
        inputs,
        ("pixel_values", *_TEXT_INPUT_KEYS),
        device,
    )
    try:
        with _INFERENCE_LOCK, torch.inference_mode():
            outputs = model(**model_inputs)
            image_features = getattr(outputs, "image_embeds", None)
            text_features = getattr(outputs, "text_embeds", None)
            if image_features is None or text_features is None:
                raise VisionUnavailable(
                    "The configured image-text model did not return image and text embeddings."
                )
            image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
            text_features = torch.nn.functional.normalize(text_features, p=2, dim=-1)
            similarities = (
                torch.matmul(image_features, text_features.T)[0]
                .detach()
                .cpu()
                .tolist()
            )
    except VisionUnavailable:
        raise
    except (RuntimeError, ValueError, TypeError) as exc:
        raise VisionUnavailable(
            "Image-text model inference failed. Check model compatibility and available memory."
        ) from exc
    ranked = sorted(
        zip(candidates, similarities, strict=True),
        key=lambda pair: pair[1],
        reverse=True,
    )
    result_count = len(candidates) if top_k is None else top_k
    if result_count < 1:
        raise ValueError("top_k must be positive.")
    return [
        {
            "category": category,
            "label": label,
            "score": round(max(0.0, min(1.0, (float(similarity) + 1.0) / 2.0)), 4),
        }
        for (category, label), similarity in ranked[:result_count]
    ]


def classify_image(data: bytes) -> list[dict[str, Any]]:
    settings = get_settings()
    return rank_image_candidates(data, _CANDIDATES, top_k=settings.clip_top_k)

