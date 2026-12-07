from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from eval.annotation_models import (
    MunicipalDisposalCase,
    RetrievalEvaluationCase,
    VisualReview,
)

DEFAULT_MANIFEST = Path("data/processed/local-unverified-dataset/manifest.jsonl")
DEFAULT_VISUAL_QUEUE = Path("eval/visual_annotation_queue.jsonl")
DEFAULT_MUNICIPAL_QUEUE = Path("eval/municipal_annotation_queue.jsonl")
DEFAULT_RETRIEVAL_QUEUE = Path("eval/retrieval_annotation_queue.jsonl")
ModelT = TypeVar("ModelT", bound=BaseModel)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read valid JSONL from {path}.") from exc
    if not rows:
        raise ValueError(f"No annotation rows found in {path}.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Every JSONL entry in {path} must be an object.")
    return rows


def _write_jsonl(path: Path, rows: list[BaseModel], replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(
                json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    temporary.replace(path)


def generate_visual_queue(
    manifest_path: Path = DEFAULT_MANIFEST,
    output_path: Path = DEFAULT_VISUAL_QUEUE,
    replace: bool = False,
) -> int:
    if output_path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --replace explicitly.")
    manifest_rows = _read_jsonl(manifest_path)
    reviews: list[VisualReview] = []
    seen: set[str] = set()
    try:
        for row in manifest_rows:
            if row.get("inclusion_status") != "included":
                continue
            image_id = row["image_id"]
            if image_id in seen:
                raise ValueError(f"Duplicate image_id in manifest: {image_id}")
            seen.add(image_id)
            reviews.append(
                VisualReview(
                    image_id=image_id,
                    relative_image_path=row["relative_image_path"],
                    source_folder_category=row.get("original_category"),
                    source_folder_normalized_category=row.get("normalized_category"),
                )
            )
    except (KeyError, ValidationError) as exc:
        raise ValueError(f"Manifest contains an invalid visual annotation row: {exc}") from exc
    if not reviews:
        raise ValueError("No included images were found in the manifest.")
    _write_jsonl(output_path, reviews, replace)
    return len(reviews)


def validate_queue(path: Path, model: type[ModelT], identifier: str) -> dict[str, Any]:
    rows = _read_jsonl(path)
    parsed: list[ModelT] = []
    try:
        parsed = [model.model_validate(row) for row in rows]
    except ValidationError as exc:
        raise ValueError(f"Annotation queue {path} failed schema validation: {exc}") from exc
    identifiers = [getattr(row, identifier) for row in parsed]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Duplicate {identifier} values in {path}.")
    return {
        "path": str(path),
        "row_count": len(parsed),
        "annotation_status_counts": dict(
            sorted(Counter(row.annotation_status for row in parsed).items())
        ),
        "reviewer_status_counts": dict(
            sorted(Counter(row.reviewer_status for row in parsed).items())
        ),
    }


def validate_queues(
    *,
    municipal_path: Path = DEFAULT_MUNICIPAL_QUEUE,
    retrieval_path: Path = DEFAULT_RETRIEVAL_QUEUE,
    visual_path: Path | None = None,
) -> dict[str, Any]:
    queues = {
        "municipal": validate_queue(municipal_path, MunicipalDisposalCase, "case_id"),
        "retrieval": validate_queue(retrieval_path, RetrievalEvaluationCase, "case_id"),
    }
    if visual_path is not None:
        queues["visual"] = validate_queue(visual_path, VisualReview, "image_id")
    return queues


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate visual review queues and validate human annotation JSONL."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser(
        "generate-visual",
        help="Create one pending visual-only annotation row per included manifest image.",
    )
    generate_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    generate_parser.add_argument("--output", type=Path, default=DEFAULT_VISUAL_QUEUE)
    generate_parser.add_argument("--replace", action="store_true")
    validate_parser = subparsers.add_parser("validate", help="Validate annotation queue schemas.")
    validate_parser.add_argument("--municipal", type=Path, default=DEFAULT_MUNICIPAL_QUEUE)
    validate_parser.add_argument("--retrieval", type=Path, default=DEFAULT_RETRIEVAL_QUEUE)
    validate_parser.add_argument("--visual", type=Path)
    args = parser.parse_args()

    if args.command == "generate-visual":
        count = generate_visual_queue(args.manifest, args.output, args.replace)
        print(f"Wrote {count} pending visual-only annotation rows to {args.output}.")
        return
    print(
        json.dumps(
            validate_queues(
                municipal_path=args.municipal,
                retrieval_path=args.retrieval,
                visual_path=args.visual,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
