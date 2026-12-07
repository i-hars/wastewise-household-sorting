from __future__ import annotations

import argparse
import re
import sys
import time
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from kb.schema import CITY_SOURCE_HOSTS
from rag.retriever import load_records

_USER_AGENT = "WasteWise source-check/0.1 (municipal guidance link verifier)"


class _PageTitle(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self.title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)


def _validate_target(url: str, city: str) -> None:
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    allowed = CITY_SOURCE_HOSTS[city]
    if parsed.scheme != "https" or not any(
        hostname == domain or hostname.endswith(f".{domain}") for domain in allowed
    ):
        raise ValueError(f"Refusing non-official or non-HTTPS URL: {url}")


def check_sources() -> int:
    unique: dict[str, str] = {}
    for record in load_records():
        unique[str(record.source_url)] = record.city
    failures = 0
    with httpx.Client(
        timeout=httpx.Timeout(15.0, connect=5.0),
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        for index, (url, city) in enumerate(unique.items()):
            _validate_target(url, city)
            try:
                with client.stream("GET", url) as response:
                    final_host = (urlparse(str(response.url)).hostname or "").lower()
                    if not any(
                        final_host == domain or final_host.endswith(f".{domain}")
                        for domain in CITY_SOURCE_HOSTS[city]
                    ):
                        print(f"ERROR {url}: redirected outside the official city domain")
                        failures += 1
                        continue
                    parser = _PageTitle()
                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" in content_type:
                        for chunk in response.iter_bytes(chunk_size=4096):
                            parser.feed(chunk.decode(response.encoding or "utf-8", errors="replace"))
                            if parser.title_parts and not parser._in_title:
                                break
                            if sum(map(len, parser.title_parts)) > 512:
                                break
            except httpx.HTTPError as exc:
                print(f"ERROR {url}: {type(exc).__name__}")
                failures += 1
                continue
            title = re.sub(r"\s+", " ", " ".join(parser.title_parts)).strip()[:160]
            status = "OK" if response.is_success and title else "CHECK"
            print(f"{status} {response.status_code} {city} {title or '[title unavailable]'} {url}")
            if not response.is_success or not title:
                failures += 1
            if index + 1 < len(unique):
                time.sleep(0.25)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check curated source URLs without saving municipal page content."
    )
    parser.add_argument("--check", action="store_true", help="Fetch and report source status/title.")
    args = parser.parse_args()
    if not args.check:
        parser.error("Use --check to verify the source URLs.")
    failures = check_sources()
    if failures:
        sys.exit(1)
    print("All source pages responded successfully; no page snapshots were written.")


if __name__ == "__main__":
    main()

