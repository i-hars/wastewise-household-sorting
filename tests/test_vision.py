from __future__ import annotations

from contextlib import nullcontext
from io import BytesIO
import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

import vision.clip_model as clip_model
from vision.clip_model import ImageValidationError, VisionUnavailable


class _Tensor:
    def __init__(self, values):
        self.values = values

    def to(self, _device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values

    @property
    def T(self):
        return _Tensor([list(row) for row in zip(*self.values, strict=True)])

    def __getitem__(self, index):
        return _Tensor(self.values[index])


def _normalize(tensor, p, dim):
    assert p == 2 and dim == -1
    rows = tensor.values
    return _Tensor(
        [
            [value / sum(component * component for component in row) ** 0.5 for value in row]
            for row in rows
        ]
    )


def _matmul(left, right):
    columns = list(zip(*right.values, strict=True))
    return _Tensor(
        [[sum(a * b for a, b in zip(row, column, strict=True)) for column in columns]
         for row in left.values]
    )


def _png(width=8, height=8):
    image = Image.new("RGB", (width, height), "white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_image_validation_preprocessing_and_dimensions():
    image = clip_model.decode_image(_png(2048, 1024), 1024 * 1024)
    assert image.mode == "RGB"
    assert image.size == (1024, 512)
    with pytest.raises(ImageValidationError):
        clip_model.decode_image(b"not an image", 1024)


def test_clip_inference_returns_top_k_cosine_candidates_not_confidence(monkeypatch):
    image_features = _Tensor([[1.0, 0.0]])
    text_features = _Tensor(
        [[0.8, 0.6], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0],
         [0.6, 0.8], [0.4, 0.9], [0.2, 0.98], [0.1, 0.99], [-0.5, 0.5]]
    )

    class Processor:
        def __call__(self, **kwargs):
            assert kwargs["padding"] == "max_length"
            assert kwargs["truncation"] is True
            assert len(kwargs["text"]) == 9
            return {"pixel_values": _Tensor([[0.0]]), "input_ids": _Tensor([[1]])}

    class Model:
        def __call__(self, *, pixel_values, input_ids):
            assert pixel_values.values == [[0.0]]
            assert input_ids.values == [[1]]
            return SimpleNamespace(
                image_embeds=image_features,
                text_embeds=text_features,
            )

    fake_torch = SimpleNamespace(
        nn=SimpleNamespace(functional=SimpleNamespace(normalize=_normalize)),
        inference_mode=nullcontext,
        matmul=_matmul,
    )
    monkeypatch.setattr(
        clip_model,
        "get_settings",
        lambda: SimpleNamespace(
            clip_model="mock-model",
            clip_revision="mock-revision",
            clip_top_k=2,
            max_image_bytes=1024 * 1024,
        ),
    )
    monkeypatch.setattr(
        clip_model,
        "_load_clip",
        lambda _name, _revision: (fake_torch, Processor(), Model(), "cpu"),
    )

    candidates = clip_model.classify_image(_png())
    assert [candidate["category"] for candidate in candidates] == ["electrical", "battery"]
    assert len(candidates) == 2
    assert all(0 <= candidate["score"] <= 1 for candidate in candidates)


def test_clip_loader_reuses_loaded_model(monkeypatch):
    calls = {"processor": 0, "model": 0}

    class Processor:
        @classmethod
        def from_pretrained(cls, _name, revision):
            assert revision == "mock-revision"
            calls["processor"] += 1
            return cls()

    class Model:
        @classmethod
        def from_pretrained(cls, _name, revision):
            assert revision == "mock-revision"
            calls["model"] += 1
            return cls()

        def get_image_features(self):
            return None

        def get_text_features(self):
            return None

        def to(self, _device):
            return self

        def eval(self):
            return None

    transformers = ModuleType("transformers")
    transformers.AutoModel = Model
    transformers.AutoProcessor = Processor
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(clip_model, "_LOADED_MODEL_KEY", None)
    monkeypatch.setattr(clip_model, "_LOADED_MODEL", None)

    first = clip_model._load_clip("mock-model", "mock-revision")
    second = clip_model._load_clip("mock-model", "mock-revision")
    assert first is second
    assert calls == {"processor": 1, "model": 1}


def test_clip_loader_reports_missing_or_invalid_weights(monkeypatch):
    class Processor:
        @classmethod
        def from_pretrained(cls, _name, revision):
            assert revision == "mock-revision"
            return cls()

    class Model:
        @classmethod
        def from_pretrained(cls, _name, revision):
            assert revision == "mock-revision"
            raise OSError("weights unavailable")

    transformers = ModuleType("transformers")
    transformers.AutoModel = Model
    transformers.AutoProcessor = Processor
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(clip_model, "_LOADED_MODEL_KEY", None)
    monkeypatch.setattr(clip_model, "_LOADED_MODEL", None)
    with pytest.raises(VisionUnavailable, match="image-text model could not be loaded"):
        clip_model._load_clip("mock-model", "mock-revision")
