from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from kb.routes import Route
from kb.schema import CITY_SOURCE_HOSTS, City

CoverageTopic = Literal[
    "household",
    "packaging_plastics",
    "paper_cardboard",
    "organic",
    "glass",
    "textiles",
    "electrical_equipment",
    "batteries",
    "hazardous_waste",
    "ambiguous",
    "unknown",
]
AnnotationStatus = Literal["unreviewed", "reviewed", "adjudicated"]

_DATASET_FILE = Path(__file__).with_name("annotation_queue.jsonl")


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    city: City
    coverage_topic: CoverageTopic
    image_path: str | None = None
    waste_item_description: str | None = None
    ground_truth_visual_category: str | None = None
    ground_truth_disposal_route: Route | None = None
    official_source_url: HttpUrl | None = None
    required_clarification: str | None = None
    annotation_status: AnnotationStatus
    annotator_id: str | None = None
    reviewed_at: date | None = None

    @field_validator("image_path")
    @classmethod
    def validate_relative_image_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value.replace("\\", "/"))
        if path.is_absolute() or PureWindowsPath(value).is_absolute() or ".." in path.parts:
            raise ValueError("Image paths must stay inside the evaluation dataset.")
        return value

    @field_validator("official_source_url")
    @classmethod
    def require_https_source(cls, value: HttpUrl | None) -> HttpUrl | None:
        if value is not None and urlsplit(str(value)).scheme != "https":
            raise ValueError("Evaluation source URLs must use HTTPS.")
        return value

    @model_validator(mode="after")
    def validate_annotation_state(self):
        labels = (
            self.waste_item_description,
            self.ground_truth_visual_category,
            self.ground_truth_disposal_route,
            self.official_source_url,
            self.required_clarification,
        )
        if self.annotation_status == "unreviewed":
            if self.image_path is not None or any(value is not None for value in labels):
                raise ValueError("Unreviewed cases must not contain images or ground-truth labels.")
            if self.annotator_id is not None or self.reviewed_at is not None:
                raise ValueError("Unreviewed cases must not claim a reviewer.")
            return self
        if not self.image_path or not self.waste_item_description:
            raise ValueError("Reviewed cases require an image and item description.")
        if not self.ground_truth_visual_category or self.ground_truth_disposal_route is None:
            raise ValueError("Reviewed cases require human-verified visual and route labels.")
        if self.ground_truth_disposal_route != Route.UNKNOWN and self.official_source_url is None:
            raise ValueError("Resolved reviewed cases require an official supporting source.")
        if self.official_source_url is not None:
            hostname = (urlsplit(str(self.official_source_url)).hostname or "").lower()
            if not any(
                hostname == allowed or hostname.endswith(f".{allowed}")
                for allowed in CITY_SOURCE_HOSTS[self.city]
            ):
                raise ValueError("Evaluation source must belong to the selected city.")
        if not self.annotator_id or not self.reviewed_at:
            raise ValueError("Reviewed cases require reviewer identity and review date.")
        return self


def load_cases(path: Path = _DATASET_FILE) -> list[EvaluationCase]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Unable to read evaluation cases from {path}.") from exc
    cases = [
        EvaluationCase.model_validate_json(line)
        for line in lines
        if line.strip()
    ]
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Evaluation case IDs must be unique.")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the unreviewed WasteWise evaluation queue.")
    parser.add_argument("--schema", action="store_true", help="Print the JSON Schema.")
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(EvaluationCase.model_json_schema(), indent=2))
        return
    cases = load_cases()
    counts = {city: sum(case.city == city for case in cases) for city in ("duesseldorf", "bonn")}
    print(
        f"Validated {len(cases)} cases (Duesseldorf: {counts['duesseldorf']}, "
        f"Bonn: {counts['bonn']}); {sum(case.annotation_status == 'unreviewed' for case in cases)} "
        "unreviewed. No accuracy metrics calculated."
    )


if __name__ == "__main__":
    main()
