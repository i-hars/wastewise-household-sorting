from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from kb.routes import Route
from kb.schema import City

Language = Literal["auto", "de", "en", "tr"]


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    city: City
    limit: int = Field(default=5, ge=1, le=10)


class AnswerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(default="", max_length=1000)
    city: City
    language: Language = "auto"
    image_base64: str | None = None


class Evidence(BaseModel):
    doc_id: str
    city: City
    title: str
    source_name: str
    source_url: HttpUrl
    excerpt: str
    route: Route
    verified: bool


class RetrievalHit(BaseModel):
    record: Evidence
    score: float
    rank: int


class RetrieveResponse(BaseModel):
    city: City
    query: str
    results: list[RetrievalHit]


class ClassificationCandidate(BaseModel):
    label: str
    score: float = Field(ge=0, le=1)
    category: str | None = None


class ClassifyResponse(BaseModel):
    model: str
    candidates: list[ClassificationCandidate]
    note: str


class UsageReport(BaseModel):
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AnswerResponse(BaseModel):
    item: str
    route: Route
    explanation: str
    source_url: HttpUrl | None
    evidence: list[Evidence]
    clarification_needed: bool
    clarification_question: str | None
    language: Literal["de", "en", "tr"]
    usage: UsageReport | None = None

    @model_validator(mode="after")
    def clarification_must_not_claim_route(self):
        if self.clarification_needed:
            if self.route != Route.UNKNOWN or not self.clarification_question:
                raise ValueError("Clarification responses must use unknown and include one question.")
        elif self.clarification_question is not None:
            raise ValueError("A clarification question is only allowed when clarification is needed.")
        if self.route == Route.UNKNOWN and not self.clarification_needed and not self.explanation:
            raise ValueError("Unresolved answers must explain that evidence is insufficient.")
        return self

