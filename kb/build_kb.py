from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag.retriever import _SEED_FILE, load_seed_records
from service.config import get_settings


def build(*, replace_existing: bool = False) -> int:
    records = load_seed_records()
    target = get_settings().ww_data / "knowledge.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        [record.model_dump(mode="json") for record in records],
        ensure_ascii=False,
        indent=2,
    )
    serialized = content + "\n"
    try:
        with target.open("x", encoding="utf-8") as output:
            output.write(serialized)
    except FileExistsError:
        existing = target.read_text(encoding="utf-8")
        if existing != serialized:
            if not replace_existing:
                raise FileExistsError(
                    f"Refusing to overwrite different runtime data at {target}; "
                    "review it and pass --replace to replace it intentionally."
                )
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=target.parent,
                    prefix="knowledge-",
                    suffix=".tmp",
                    delete=False,
                ) as output:
                    temporary = Path(output.name)
                    output.write(serialized)
                temporary.replace(target)
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and materialize the curated seed KB.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace a different runtime KB after reviewing it.",
    )
    args = parser.parse_args()
    count = build(replace_existing=args.replace)
    print(f"Validated and wrote {count} records from {_SEED_FILE.name}.")


if __name__ == "__main__":
    main()

