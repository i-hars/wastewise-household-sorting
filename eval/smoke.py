from rag.retriever import search
from kb.routes import Route


def main() -> None:
    cases = (
        ("paper cardboard", "duesseldorf", Route.PAPER_CARDBOARD),
        ("battery", "bonn", Route.HAZARDOUS_WASTE),
        ("banana peel", "duesseldorf", Route.ORGANIC_WASTE),
        ("glass bottle", "bonn", Route.GLASS),
    )
    for query, city, expected in cases:
        results = search(query, city, limit=1)
        if not results or results[0]["record"].route != expected:
            raise SystemExit(f"Smoke check failed: {city} / {query}")
        if results[0]["record"].city != city:
            raise SystemExit(f"City filter failed: {city} / {query}")
    print(f"Passed {len(cases)} deterministic retrieval smoke checks.")


if __name__ == "__main__":
    main()

