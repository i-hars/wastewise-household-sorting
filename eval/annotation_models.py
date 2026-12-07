from __future__ import annotations

from datetime import date
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from kb.routes import Route
from kb.schema import CITY_SOURCE_HOSTS, City

AnnotationStatus = Literal["pending", "reviewed", "disputed", "adjudicated", "excluded"]
ReviewerStatus = Literal["pending", "reviewed", "disputed", "excluded"]
AdjudicationStatus = Literal["pending", "adjudicated", "not_required"]
VisualCategory = Literal[
    "cardboard",
    "e-waste",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "textile",
    "trash",
]


def _validate_relative_path(value: str | None) -> str | None:
    if value is None:
        return None
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(value).is_absolute() or ".." in path.parts:
        raise ValueError("Annotation image paths must stay inside the dataset root.")
    return value


def _validate_city_source(value: HttpUrl | None, city: City) -> HttpUrl | None:
    if value is None:
        return None
    parsed = urlsplit(str(value))
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme != "https":
        raise ValueError("Municipal annotation sources must use HTTPS.")
    if not any(
        hostname == allowed or hostname.endswith(f".{allowed}")
        for allowed in CITY_SOURCE_HOSTS[city]
    ):
        raise ValueError("Municipal source host does not match the selected city.")
    return value


def _validate_adjudication_state(
    annotation_status: AnnotationStatus,
    adjudication_status: AdjudicationStatus,
    adjudicator_id: str | None,
    adjudicated_at: date | None,
) -> None:
    if annotation_status == "adjudicated":
        if adjudication_status != "adjudicated" or not adjudicator_id or not adjudicated_at:
            raise ValueError("Adjudicated annotations require adjudicator identity and date.")
        return
    if adjudication_status == "adjudicated" or adjudicator_id or adjudicated_at:
        raise ValueError("Adjudication metadata is only valid for adjudicated annotations.")
    if annotation_status in {"pending", "disputed"} and adjudication_status != "pending":
        raise ValueError("Pending or disputed annotations must remain pending adjudication.")


class VisualReview(BaseModel):
    """Human review for visual/material labels only; contains no disposal route."""

    model_config = ConfigDict(extra="forbid")

    image_id: str = Field(min_length=1)
    relative_image_path: str
    source_folder_category: str | None = None
    source_folder_normalized_category: VisualCategory | None = None
    reviewed_visual_category: VisualCategory | None = None
    visible_materials: list[str] = Field(default_factory=list)
    reviewer_category_votes: dict[str, VisualCategory] = Field(default_factory=dict)
    annotation_status: AnnotationStatus = "pending"
    reviewer_status: ReviewerStatus = "pending"
    reviewer_ids: list[str] = Field(default_factory=list)
    reviewed_at: date | None = None
    adjudication_status: AdjudicationStatus = "pending"
    adjudicator_id: str | None = None
    adjudicated_at: date | None = None
    exclusion_reason: str | None = None

    _safe_path = field_validator("relative_image_path")(_validate_relative_path)

    @model_validator(mode="after")
    def validate_review_state(self):
        _validate_adjudication_state(
            self.annotation_status,
            self.adjudication_status,
            self.adjudicator_id,
            self.adjudicated_at,
        )
        if self.annotation_status == "pending":
            if (
                self.reviewed_visual_category
                or self.reviewer_ids
                or self.reviewer_category_votes
                or self.reviewed_at
                or self.reviewer_status != "pending"
            ):
                raise ValueError("Pending visual reviews cannot contain human labels or reviewer data.")
        elif self.annotation_status == "excluded":
            if not self.exclusion_reason:
                raise ValueError("Excluded visual reviews require an exclusion reason.")
            if self.reviewed_visual_category is not None:
                raise ValueError("Excluded visual reviews cannot claim a ground-truth category.")
            if self.reviewer_category_votes:
                raise ValueError("Excluded visual reviews cannot claim human category votes.")
            if self.reviewer_status != "excluded":
                raise ValueError("Excluded visual reviews must retain excluded reviewer status.")
        else:
            if not self.reviewer_ids or not self.reviewed_at:
                raise ValueError("Reviewed visual labels require reviewer identity and date.")
            if len(set(self.reviewer_ids)) != len(self.reviewer_ids):
                raise ValueError("Visual reviewer IDs must be unique.")
            if set(self.reviewer_category_votes) != set(self.reviewer_ids):
                raise ValueError("Visual reviews must preserve each reviewer's category vote.")
            if self.annotation_status in {"reviewed", "adjudicated"} and not self.reviewed_visual_category:
                raise ValueError("Reviewed visual labels require a human category.")
            if self.annotation_status == "reviewed" and any(
                category != self.reviewed_visual_category
                for category in self.reviewer_category_votes.values()
            ):
                raise ValueError("Reviewed visual labels must agree with reviewer category votes.")
        if self.annotation_status == "disputed" and self.reviewer_status != "disputed":
            raise ValueError("Disputed visual reviews must retain disputed reviewer status.")
        if self.annotation_status == "disputed" and len(set(self.reviewer_ids)) < 2:
            raise ValueError("Disputed visual labels require two distinct reviewers.")
        if self.annotation_status == "disputed" and (
            set(self.reviewer_ids) != set(self.reviewer_category_votes)
            or len(set(self.reviewer_category_votes.values())) < 2
        ):
            raise ValueError("Disputed visual labels must preserve conflicting reviewer votes.")
        if self.annotation_status == "reviewed" and self.reviewer_status != "reviewed":
            raise ValueError("Reviewed visual labels must retain reviewed reviewer status.")
        if self.annotation_status == "adjudicated":
            if self.reviewer_status != "reviewed":
                raise ValueError("Adjudicated visual labels must have reviewed reviewer status.")
        return self


class MunicipalReviewerProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(min_length=1)
    object_description: str = Field(min_length=1, max_length=160)
    visible_materials_components: list[str] = Field(default_factory=list)
    correct_disposal_route: Route
    clarification_required: bool
    clarification_question: str | None = None
    official_source_url: HttpUrl | None = None
    supporting_evidence: str | None = None

    @model_validator(mode="after")
    def validate_proposal(self):
        if self.clarification_required:
            if (
                self.correct_disposal_route != Route.UNKNOWN
                or not self.clarification_question
                or self.official_source_url is None
                or not self.supporting_evidence
            ):
                raise ValueError("Clarification proposals require unknown route and official evidence.")
        elif self.clarification_question is not None:
            raise ValueError("A proposal clarification question requires clarification_required.")
        if self.correct_disposal_route != Route.UNKNOWN and (
            self.official_source_url is None or not self.supporting_evidence
        ):
            raise ValueError("Resolved proposals require official source and evidence.")
        return self


class MunicipalDisposalCase(BaseModel):
    """Human-reviewed city-specific disposal ground truth, separate from visual labels."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    image_id: str | None = None
    relative_image_path: str | None = None
    coverage_topic: str
    object_description: str | None = None
    visible_materials_components: list[str] = Field(default_factory=list)
    city: City
    correct_disposal_route: Route | None = None
    clarification_required: bool | None = None
    clarification_question: str | None = None
    reviewer_proposals: list[MunicipalReviewerProposal] = Field(default_factory=list)
    official_source_url: HttpUrl | None = None
    supporting_evidence: str | None = None
    annotation_status: AnnotationStatus = "pending"
    reviewer_status: ReviewerStatus = "pending"
    reviewer_ids: list[str] = Field(default_factory=list)
    reviewed_at: date | None = None
    adjudication_status: AdjudicationStatus = "pending"
    adjudicator_id: str | None = None
    adjudicated_at: date | None = None
    exclusion_reason: str | None = None

    _safe_path = field_validator("relative_image_path")(_validate_relative_path)

    @field_validator("official_source_url")
    @classmethod
    def validate_source_host(cls, value: HttpUrl | None, info):
        city = info.data.get("city")
        if city is None:
            return value
        return _validate_city_source(value, city)

    @model_validator(mode="after")
    def validate_annotation_state(self):
        _validate_adjudication_state(
            self.annotation_status,
            self.adjudication_status,
            self.adjudicator_id,
            self.adjudicated_at,
        )
        if self.annotation_status == "pending":
            if any(
                value is not None
                for value in (
                    self.object_description,
                    self.correct_disposal_route,
                    self.clarification_required,
                    self.official_source_url,
                    self.supporting_evidence,
                    self.reviewed_at,
                    self.adjudicator_id,
                    self.adjudicated_at,
                )
            ) or self.reviewer_ids or self.reviewer_proposals or self.reviewer_status != "pending":
                raise ValueError("Pending municipal cases must not contain ground-truth labels.")
            return self
        if self.annotation_status == "excluded":
            if not self.exclusion_reason:
                raise ValueError("Excluded municipal cases require a reason.")
            if self.correct_disposal_route is not None:
                raise ValueError("Excluded municipal cases cannot claim a disposal route.")
            if self.reviewer_status != "excluded":
                raise ValueError("Excluded municipal cases must retain excluded reviewer status.")
            return self
        if not self.image_id or not self.object_description:
            raise ValueError("Reviewed municipal cases require an image and concise description.")
        if not self.reviewer_ids or not self.reviewed_at:
            raise ValueError("Reviewed municipal cases require reviewer IDs and a review date.")
        if len(set(self.reviewer_ids)) != len(self.reviewer_ids):
            raise ValueError("Municipal reviewer IDs must be unique.")
        if {proposal.reviewer_id for proposal in self.reviewer_proposals} != set(self.reviewer_ids):
            raise ValueError("Reviewed municipal cases must preserve each reviewer's proposal.")
        for proposal in self.reviewer_proposals:
            _validate_city_source(proposal.official_source_url, self.city)
        if self.annotation_status == "disputed":
            if self.reviewer_status != "disputed":
                raise ValueError("Disputed municipal cases must retain disputed reviewer status.")
            if len(set(self.reviewer_ids)) < 2:
                raise ValueError("Disputed cases require at least two distinct reviewers.")
            if self.adjudication_status != "pending":
                raise ValueError("Disputed cases require pending adjudication.")
            return self
        if self.reviewer_status != "reviewed":
            raise ValueError("Reviewed municipal cases must retain reviewed reviewer status.")
        if self.correct_disposal_route is None or self.clarification_required is None:
            raise ValueError("Reviewed cases require route and clarification labels.")
        if self.clarification_required and self.correct_disposal_route != Route.UNKNOWN:
            raise ValueError("Clarification-required cases must use the unknown route.")
        if self.correct_disposal_route != Route.UNKNOWN:
            if self.official_source_url is None or not self.supporting_evidence:
                raise ValueError("Resolved cases require official URL and supporting evidence.")
        if self.clarification_required:
            if (
                self.correct_disposal_route != Route.UNKNOWN
                or not self.clarification_question
                or self.official_source_url is None
                or not self.supporting_evidence
            ):
                raise ValueError(
                    "Clarification cases require unknown route, one question, and official evidence."
                )
        elif self.clarification_question is not None:
            raise ValueError("A clarification question is only allowed when required.")
        if self.annotation_status == "reviewed" and any(
            proposal.correct_disposal_route != self.correct_disposal_route
            or proposal.clarification_required != self.clarification_required
            for proposal in self.reviewer_proposals
        ):
            raise ValueError("Reviewed municipal labels must agree with reviewer proposals.")
        if self.annotation_status == "adjudicated":
            if self.reviewer_status != "reviewed":
                raise ValueError("Adjudicated municipal cases must have reviewed reviewer status.")
        return self


class RetrievalEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    city: City
    coverage_topic: str | None = None
    image_path: str | None = None
    query: str | None = None
    relevant_doc_ids: list[str] = Field(default_factory=list)
    relevant_source_urls: list[HttpUrl] = Field(default_factory=list)
    reviewer_relevance_votes: dict[str, list[str]] = Field(default_factory=dict)
    annotation_status: AnnotationStatus = "pending"
    reviewer_status: ReviewerStatus = "pending"
    reviewer_ids: list[str] = Field(default_factory=list)
    reviewed_at: date | None = None
    adjudication_status: AdjudicationStatus = "pending"
    adjudicator_id: str | None = None
    adjudicated_at: date | None = None
    exclusion_reason: str | None = None

    _safe_path = field_validator("image_path")(_validate_relative_path)

    @field_validator("relevant_source_urls")
    @classmethod
    def validate_source_hosts(cls, values: list[HttpUrl], info):
        city = info.data.get("city")
        if city is None:
            return values
        for value in values:
            _validate_city_source(value, city)
        return values

    @model_validator(mode="after")
    def require_reviewed_relevance(self):
        _validate_adjudication_state(
            self.annotation_status,
            self.adjudication_status,
            self.adjudicator_id,
            self.adjudicated_at,
        )
        if self.annotation_status == "pending":
            if (
                self.query is not None
                or self.relevant_doc_ids
                or self.relevant_source_urls
                or self.reviewer_relevance_votes
                or self.reviewer_ids
                or self.reviewer_status != "pending"
            ):
                raise ValueError("Pending retrieval cases cannot contain gold relevance judgments.")
        elif self.annotation_status in {"reviewed", "adjudicated"}:
            if not self.query or not (self.relevant_doc_ids or self.relevant_source_urls):
                raise ValueError("Reviewed retrieval cases require query and relevant evidence.")
            if not self.reviewer_ids or not self.reviewed_at:
                raise ValueError("Reviewed retrieval cases require reviewer IDs and date.")
            if set(self.reviewer_relevance_votes) != set(self.reviewer_ids):
                raise ValueError(
                    "Reviewed retrieval cases must preserve each reviewer's relevance votes."
                )
            if self.annotation_status == "reviewed" and self.reviewer_status != "reviewed":
                raise ValueError("Reviewed retrieval cases must retain reviewed reviewer status.")
            if self.annotation_status == "adjudicated" and self.reviewer_status != "reviewed":
                raise ValueError("Adjudicated retrieval cases must have reviewed reviewer status.")
        elif self.annotation_status == "disputed":
            if not self.query or len(set(self.reviewer_ids)) < 2:
                raise ValueError("Disputed retrieval cases require query and two reviewers.")
            if self.reviewer_status != "disputed":
                raise ValueError("Disputed retrieval cases must retain disputed reviewer status.")
            if set(self.reviewer_relevance_votes) != set(self.reviewer_ids):
                raise ValueError(
                    "Disputed retrieval cases must preserve each reviewer's relevance votes."
                )
        elif self.annotation_status == "excluded":
            if not self.exclusion_reason or self.reviewer_status != "excluded":
                raise ValueError("Excluded retrieval cases require reviewer status and reason.")
        return self
