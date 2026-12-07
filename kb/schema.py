from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from kb.routes import Route

City = Literal["duesseldorf", "bonn"]

CITY_SOURCE_HOSTS: dict[str, tuple[str, ...]] = {
    "duesseldorf": ("awista-kommunal.de", "duesseldorf.de"),
    "bonn": ("bonnorange.de", "bonn.de"),
}


class KnowledgeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=120)
    city: City
    title: str = Field(min_length=1, max_length=200)
    source_name: str = Field(min_length=1, max_length=120)
    source_url: HttpUrl
    excerpt: str = Field(min_length=10, max_length=700)
    language: str = Field(default="de", pattern="^(de|en|tr)$")
    route: Route
    item_terms: list[str] = Field(min_length=1, max_length=60)
    verified: bool
    verified_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    clarification: str | None = Field(default=None, max_length=240)

    @field_validator("source_url")
    @classmethod
    def require_official_city_host(cls, value: HttpUrl, info):
        city = info.data.get("city")
        hostname = (urlparse(str(value)).hostname or "").lower()
        if not city or not any(
            hostname == allowed or hostname.endswith(f".{allowed}")
            for allowed in CITY_SOURCE_HOSTS[city]
        ):
            raise ValueError("source URL host is not allowlisted for this city")
        if value.scheme != "https":
            raise ValueError("official source URLs must use HTTPS")
        return value

