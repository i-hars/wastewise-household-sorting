from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import statistics
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

DATASET_SOURCE = "unverified local dataset"
DATASET_CANDIDATE_SOURCE_URL = (
    "https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset"
)
DATASET_PROVENANCE_STATUS = "unverified"
DATASET_PROVENANCE_NOTE = (
    "The candidate Kaggle URL is retained from prior project context, but has not been matched "
    "to this local copy. License status was not checked."
)
DEFAULT_SOURCE = Path("data/external/new-dataset-trash-type-v2")
DEFAULT_OUTPUT = Path("data/processed/local-unverified-dataset")
DEFAULT_SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SUPPORTED_CATEGORIES = (
    "cardboard",
    "e-waste",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "textile",
    "trash",
)
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
_IMAGE_SUFFIXES = {
    ".avif",
    ".bmp",
    ".gif",
    ".heic",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
_CATEGORY_ALIASES = {
    "cardboard": "cardboard",
    "e-waste": "e-waste",
    "e_waste": "e-waste",
    "ewaste": "e-waste",
    "electronic": "e-waste",
    "electronics": "e-waste",
    "glass": "glass",
    "metal": "metal",
    "organic": "organic",
    "paper": "paper",
    "plastic": "plastic",
    "textile": "textile",
    "textiles": "textile",
    "trash": "trash",
}


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


class _BKTree:
    def __init__(self) -> None:
        self.root: tuple[int, list[int], dict[int, Any]] | None = None

    @staticmethod
    def _distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = (value, [index], {})
            return
        node = self.root
        while True:
            distance = self._distance(value, node[0])
            if distance == 0:
                node[1].append(index)
                return
            child = node[2].get(distance)
            if child is None:
                node[2][distance] = (value, [index], {})
                return
            node = child

    def query(self, value: int, threshold: int) -> list[int]:
        if self.root is None:
            return []
        matches: list[int] = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = self._distance(value, node[0])
            if distance <= threshold:
                matches.extend(node[1])
            lower = distance - threshold
            upper = distance + threshold
            pending.extend(
                child
                for edge_distance, child in node[2].items()
                if lower <= edge_distance <= upper
            )
        return matches


def _normalize_category(value: str) -> str | None:
    normalized = value.strip().casefold().replace(" ", "-")
    return _CATEGORY_ALIASES.get(normalized)


def _source_category(relative_path: Path) -> str | None:
    for part in relative_path.parts[:-1]:
        category = _normalize_category(part)
        if category:
            return part
    return None


def _group_id(kind: str, value: str) -> str:
    return hashlib.sha256(f"{kind}:{value}".encode("utf-8")).hexdigest()[:24]


def dataset_provenance() -> dict[str, Any]:
    return {
        "status": DATASET_PROVENANCE_STATUS,
        "candidate_source_url": DATASET_CANDIDATE_SOURCE_URL,
        "candidate_source_url_status": "unverified_for_local_tree",
        "release_version": None,
        "release_date": None,
        "license_status": "not_checked",
        "license_name": None,
        "license_url": None,
        "note": DATASET_PROVENANCE_NOTE,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _difference_hash(image: Image.Image) -> int:
    pixels = list(ImageOps.grayscale(image).resize((9, 8)).tobytes())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def _decode_metadata(path: Path) -> tuple[str | None, int | None, int | None, int | None]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image_format = image.format
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                difference_hash = _difference_hash(image)
        return image_format, width, height, difference_hash
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ):
        return None, None, None, None


def _scan_dataset(
    root: Path,
    near_duplicate_distance: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not 0 <= near_duplicate_distance <= 16:
        raise ValueError("Near-duplicate distance must be between 0 and 16.")

    records: list[dict[str, Any]] = []
    root_files = sorted(root.rglob("*"), key=lambda path: path.as_posix().casefold())
    for path in root_files:
        if not path.is_file() or path.is_symlink():
            continue
        relative_path = path.relative_to(root)
        source_category = _source_category(relative_path)
        image_format, width, height, difference_hash = _decode_metadata(path)
        if image_format is None and path.suffix.casefold() not in _IMAGE_SUFFIXES:
            continue

        normalized_category = (
            _normalize_category(source_category) if source_category is not None else None
        )
        exclusion_reason = None
        if image_format is None:
            exclusion_reason = "unreadable_or_corrupt_image"
        elif image_format not in SUPPORTED_IMAGE_FORMATS:
            exclusion_reason = f"unsupported_format:{image_format}"
        elif normalized_category is None:
            exclusion_reason = "unmapped_source_category"

        relative = relative_path.as_posix()
        records.append(
            {
                "image_id": hashlib.sha256(relative.encode("utf-8")).hexdigest()[:24],
                "relative_image_path": relative,
                "original_category": source_category,
                "normalized_category": normalized_category,
                "image_format": image_format,
                "width": width,
                "height": height,
                "file_size_bytes": path.stat().st_size,
                "file_sha256": _sha256(path),
                "difference_hash": f"{difference_hash:016x}" if difference_hash is not None else None,
                "duplicate_status": "not_checked",
                "duplicate_of": None,
                "duplicate_group_id": None,
                "exact_duplicate_group_id": None,
                "near_duplicate_status": "not_flagged",
                "near_duplicate_group_id": None,
                "near_duplicate_distance_threshold": near_duplicate_distance,
                "dataset_source": DATASET_SOURCE,
                "dataset_source_url": DATASET_CANDIDATE_SOURCE_URL,
                "dataset_source_url_status": "unverified_for_local_tree",
                "dataset_release_version": None,
                "dataset_release_date": None,
                "dataset_license_status": "not_checked",
                "dataset_license": None,
                "dataset_license_url": None,
                "dataset_provenance_status": DATASET_PROVENANCE_STATUS,
                "dataset_provenance_note": DATASET_PROVENANCE_NOTE,
                "inclusion_status": "included" if exclusion_reason is None else "excluded",
                "exclusion_reason": exclusion_reason,
            }
        )

    near_duplicate_candidates = _assign_duplicate_groups(records, near_duplicate_distance)
    return records, near_duplicate_candidates


def scan_dataset(root: Path, near_duplicate_distance: int = 4) -> list[dict[str, Any]]:
    records, _ = _scan_dataset(root, near_duplicate_distance)
    return records


def _assign_duplicate_groups(
    records: list[dict[str, Any]],
    near_duplicate_distance: int,
) -> list[dict[str, Any]]:
    exact_groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        exact_groups[record["file_sha256"]].append(index)

    canonical_by_sha: dict[str, int] = {}
    for file_sha256, indices in exact_groups.items():
        canonical = min(indices, key=lambda index: records[index]["relative_image_path"])
        canonical_by_sha[file_sha256] = canonical
        group_id = _group_id("sha256", file_sha256)
        for index in indices:
            record = records[index]
            record["duplicate_group_id"] = group_id
            record["exact_duplicate_group_id"] = group_id
            if len(indices) == 1:
                record["duplicate_status"] = "unique"
            elif index == canonical:
                record["duplicate_status"] = "canonical"
            else:
                record["duplicate_status"] = "exact_duplicate"
                record["duplicate_of"] = records[canonical]["image_id"]

    union_find = _UnionFind(len(records))
    tree = _BKTree()
    unique_indices = sorted(
        canonical_by_sha.values(),
        key=lambda index: records[index]["relative_image_path"],
    )
    candidate_edges: list[tuple[int, int, int]] = []
    for index in unique_indices:
        record = records[index]
        hash_text = record["difference_hash"]
        value = int(hash_text, 16) if hash_text is not None else None
        if value is None:
            continue
        for match in tree.query(value, near_duplicate_distance):
            distance = _BKTree._distance(value, int(records[match]["difference_hash"], 16))
            union_find.union(index, match)
            candidate_edges.append((index, match, distance))
        tree.add(value, index)

    near_groups: dict[int, list[int]] = defaultdict(list)
    candidate_indices = {index for edge in candidate_edges for index in edge[:2]}
    for index in candidate_indices:
        near_groups[union_find.find(index)].append(index)

    group_id_by_index: dict[int, str] = {}
    for indices in near_groups.values():
        canonical = min(indices, key=lambda index: records[index]["relative_image_path"])
        group_id = _group_id("dhash", records[canonical]["image_id"])
        for index in indices:
            group_id_by_index[index] = group_id
            file_sha256 = records[index]["file_sha256"]
            for duplicate_index in exact_groups[file_sha256]:
                group_id_by_index[duplicate_index] = group_id

    for index, group_id in group_id_by_index.items():
        records[index]["near_duplicate_status"] = "candidate"
        records[index]["near_duplicate_group_id"] = group_id

    candidates = []
    for left_index, right_index, distance in candidate_edges:
        left = records[left_index]
        right = records[right_index]
        candidates.append(
            {
                "near_duplicate_group_id": group_id_by_index[left_index],
                "left_image_id": left["image_id"],
                "left_relative_image_path": left["relative_image_path"],
                "left_file_sha256": left["file_sha256"],
                "left_original_category": left["original_category"],
                "left_normalized_category": left["normalized_category"],
                "right_image_id": right["image_id"],
                "right_relative_image_path": right["relative_image_path"],
                "right_file_sha256": right["file_sha256"],
                "right_original_category": right["original_category"],
                "right_normalized_category": right["normalized_category"],
                "dhash_hamming_distance": distance,
                "heuristic_only": True,
            }
        )
    candidates.sort(
        key=lambda pair: (
            pair["near_duplicate_group_id"],
            pair["left_relative_image_path"],
            pair["right_relative_image_path"],
        )
    )
    return candidates


def _split_counts(
    records: list[dict[str, Any]],
    fractions: tuple[float, float, float],
    seed: int,
) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["inclusion_status"] == "included":
            grouped[record["duplicate_group_id"]].append(record)

    classes: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for group_id, members in grouped.items():
        category_counts = Counter(member["normalized_category"] for member in members)
        primary_category = sorted(
            category_counts,
            key=lambda category: (-category_counts[category], category),
        )[0]
        classes[primary_category].append((group_id, members))

    randomizer = random.Random(seed)
    assignments: dict[str, str] = {}
    split_names = ("train", "validation", "test")
    for category, category_groups in sorted(classes.items()):
        total = sum(len(members) for _, members in category_groups)
        targets = [total * fraction for fraction in fractions]
        current = [0, 0, 0]
        randomizer.shuffle(category_groups)
        category_groups.sort(key=lambda group: -len(group[1]))
        for group_id, members in category_groups:
            size = len(members)
            choice = min(
                range(3),
                key=lambda split_index: (
                    sum(
                        (
                            current[index]
                            + (size if index == split_index else 0)
                            - targets[index]
                        )
                        ** 2
                        for index in range(3)
                    ),
                    split_index,
                ),
            )
            assignments[group_id] = split_names[choice]
            current[choice] += size

    return assignments


def build_split_manifest(
    records: list[dict[str, Any]],
    seed: int = 42,
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
) -> list[dict[str, Any]]:
    if len(fractions) != 3 or any(fraction <= 0 for fraction in fractions):
        raise ValueError("Provide positive train, validation, and test fractions.")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.")
    assignments = _split_counts(records, fractions, seed)
    splits = [
        {
            "image_id": record["image_id"],
            "relative_image_path": record["relative_image_path"],
            "normalized_category": record["normalized_category"],
            "duplicate_group_id": record["duplicate_group_id"],
            "exact_duplicate_group_id": record["exact_duplicate_group_id"],
            "near_duplicate_group_id": record["near_duplicate_group_id"],
            "near_duplicate_status": record["near_duplicate_status"],
            "split": assignments[record["duplicate_group_id"]],
            "dataset_source": DATASET_SOURCE,
            "dataset_provenance_status": DATASET_PROVENANCE_STATUS,
            "dataset_license_status": "not_checked",
            "split_version": 1,
            "random_seed": seed,
            "fractions": {
                "train": fractions[0],
                "validation": fractions[1],
                "test": fractions[2],
            },
        }
        for record in records
        if record["inclusion_status"] == "included"
    ]
    group_splits: dict[str, set[str]] = defaultdict(set)
    for split in splits:
        group_splits[split["duplicate_group_id"]].add(split["split"])
    if any(len(group_values) != 1 for group_values in group_splits.values()):
        raise RuntimeError("Duplicate group leakage detected across splits.")
    return splits


def summarize_dataset(
    records: list[dict[str, Any]],
    splits: list[dict[str, Any]],
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
    near_duplicate_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    included = [record for record in records if record["inclusion_status"] == "included"]
    excluded = [record for record in records if record["inclusion_status"] == "excluded"]
    dimensions = [
        record["width"] * record["height"]
        for record in included
        if record["width"] is not None and record["height"] is not None
    ]
    split_counts: dict[str, Counter[str]] = {
        split_name: Counter() for split_name in ("train", "validation", "test")
    }
    split_lookup = {split["image_id"]: split["split"] for split in splits}
    for record in included:
        split_counts[split_lookup[record["image_id"]]][record["normalized_category"]] += 1
    exact_group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    near_group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["duplicate_group_id"]:
            exact_group_members[record["duplicate_group_id"]].append(record)
        if record["near_duplicate_group_id"]:
            near_group_members[record["near_duplicate_group_id"]].append(record)
    exact_duplicate_groups = []
    for group_id, members in exact_group_members.items():
        if len(members) < 2:
            continue
        categories = sorted(
            {member["normalized_category"] or "<unmapped>" for member in members}
        )
        exact_duplicate_groups.append(
            {
                "duplicate_group_id": group_id,
                "file_sha256": members[0]["file_sha256"],
                "paths": sorted(member["relative_image_path"] for member in members),
                "original_categories": sorted(
                    {member["original_category"] or "<unmapped>" for member in members}
                ),
                "normalized_categories": categories,
                "conflicting_categories": len(categories) > 1,
            }
        )
    exact_duplicate_groups.sort(key=lambda group: group["duplicate_group_id"])
    split_by_image_id = {split["image_id"]: split["split"] for split in splits}
    near_groups_crossing_splits = sum(
        len({split_by_image_id[member["image_id"]] for member in members if member["image_id"] in split_by_image_id}) > 1
        for members in near_group_members.values()
    )
    candidate_pairs = near_duplicate_candidates or []
    near_cross_split_pairs = sum(
        candidate.get("crosses_split", False) for candidate in candidate_pairs
    )
    widths = [record["width"] for record in included if record["width"] is not None]
    heights = [record["height"] for record in included if record["height"] is not None]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": DATASET_SOURCE,
        "dataset_provenance": dataset_provenance(),
        "seed": seed,
        "split_fractions": dict(zip(("train", "validation", "test"), fractions, strict=True)),
        "files_scanned": len(records),
        "included_images": len(included),
        "excluded_images": len(excluded),
        "included_class_counts": dict(sorted(Counter(
            record["normalized_category"] for record in included
        ).items())),
        "original_category_counts": dict(sorted(Counter(
            record["original_category"] or "<unmapped>" for record in records
        ).items())),
        "excluded_reasons": dict(sorted(Counter(
            record["exclusion_reason"] for record in excluded
        ).items())),
        "image_formats": dict(sorted(Counter(
            record["image_format"] or "<unreadable>" for record in records
        ).items())),
        "dimensions_pixels": {
            "min": min(dimensions) if dimensions else None,
            "median": statistics.median(dimensions) if dimensions else None,
            "max": max(dimensions) if dimensions else None,
        },
        "dimensions_width_px": {
            "min": min(widths) if widths else None,
            "median": statistics.median(widths) if widths else None,
            "max": max(widths) if widths else None,
        },
        "dimensions_height_px": {
            "min": min(heights) if heights else None,
            "median": statistics.median(heights) if heights else None,
            "max": max(heights) if heights else None,
        },
        "file_size_bytes": {
            "min": min((record["file_size_bytes"] for record in records), default=None),
            "median": statistics.median(
                record["file_size_bytes"] for record in records
            ) if records else None,
            "max": max((record["file_size_bytes"] for record in records), default=None),
            "total": sum(record["file_size_bytes"] for record in records),
        },
        "duplicate_status_counts": dict(sorted(Counter(
            record["duplicate_status"] for record in records
        ).items())),
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_extra_file_count": sum(
            len(group["paths"]) - 1 for group in exact_duplicate_groups
        ),
        "exact_duplicate_groups": exact_duplicate_groups,
        "near_duplicate_policy": {
            "method": "64-bit dHash connected components",
            "maximum_hamming_distance": (
                records[0]["near_duplicate_distance_threshold"] if records else None
            ),
            "interpretation": "heuristic candidates only; not confirmed duplicates",
            "used_for_split_grouping": False,
        },
        "near_duplicate_candidate_group_count": len(near_group_members),
        "near_duplicate_candidate_pair_count": (
            len(candidate_pairs) if near_duplicate_candidates is not None else None
        ),
        "near_duplicate_groups_spanning_splits": near_groups_crossing_splits,
        "near_duplicate_candidate_pairs_spanning_splits": (
            near_cross_split_pairs if near_duplicate_candidates is not None else None
        ),
        "near_duplicate_cross_category_group_count": sum(
            len(
                {
                    member["normalized_category"] or "<unmapped>"
                    for member in members
                }
            ) > 1
            for members in near_group_members.values()
        ),
        "split_class_counts": {
            split_name: dict(sorted(counts.items()))
            for split_name, counts in split_counts.items()
        },
        "split_sample_counts": {
            split_name: sum(counts.values())
            for split_name, counts in split_counts.items()
        },
        "label_caveat": (
            "Normalized values derive from source-folder labels and are not human-verified "
            "visual annotations or municipal disposal routes."
        ),
    }


def _write_json(path: Path, value: Any, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_text(path: Path, value: str, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _split_distribution_svg(summary: dict[str, Any]) -> str:
    split_names = ("train", "validation", "test")
    colors = {"train": "#4c78a8", "validation": "#f2cf5b", "test": "#e45756"}
    counts_by_split = summary["split_class_counts"]
    categories = [
        category
        for category in SUPPORTED_CATEGORIES
        if any(counts_by_split[split].get(category, 0) for split in split_names)
    ]
    totals = {
        category: sum(counts_by_split[split].get(category, 0) for split in split_names)
        for category in categories
    }
    maximum = max(totals.values(), default=1)
    chart_width = 620
    row_height = 30
    width = 1100
    height = 72 + row_height * len(categories)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="title description">',
        "<title id=\"title\">Dataset split distribution by source category</title>",
        "<desc id=\"description\">Stacked train, validation, and test counts for each category.</desc>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    legend_x = 160
    for split in split_names:
        parts.extend(
            [
                f'<rect x="{legend_x}" y="22" width="14" height="14" fill="{colors[split]}"/>',
                f'<text x="{legend_x + 20}" y="34" font-family="sans-serif" font-size="14">'
                f"{html.escape(split)}</text>",
            ]
        )
        legend_x += 150

    for index, category in enumerate(categories):
        y = 52 + index * row_height
        parts.append(
            f'<text x="12" y="{y + 17}" font-family="sans-serif" font-size="14">'
            f"{html.escape(category)}</text>"
        )
        x = 160
        for split in split_names:
            count = counts_by_split[split].get(category, 0)
            segment_width = chart_width * count / maximum
            if count:
                parts.append(
                    f'<rect x="{x:.2f}" y="{y}" width="{segment_width:.2f}" height="20" '
                    f'fill="{colors[split]}"><title>{html.escape(split)}: {count}</title></rect>'
                )
                x += segment_width
        split_counts = " / ".join(
            str(counts_by_split[split].get(category, 0)) for split in split_names
        )
        parts.append(
            f'<text x="{160 + chart_width + 16}" y="{y + 16}" font-family="sans-serif" '
            f'font-size="13">{totals[category]} total ({split_counts})</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def prepare_dataset(
    source: Path,
    output_dir: Path,
    seed: int = 42,
    near_duplicate_distance: int = 4,
    replace: bool = False,
) -> dict[str, Any]:
    output_dir = output_dir.expanduser()
    output_paths = (
        output_dir / "manifest.jsonl",
        output_dir / "splits.jsonl",
        output_dir / "summary.json",
        output_dir / "near_duplicate_candidates.jsonl",
        output_dir / "split_distribution.svg",
    )
    existing = [path for path in output_paths if path.exists()]
    if existing and not replace:
        raise FileExistsError(
            f"Output already exists ({existing[0]}); pass --replace after preserving it."
        )
    records, near_duplicate_candidates = _scan_dataset(source, near_duplicate_distance)
    if not records:
        raise ValueError(
            f"No image files found under {source}. Confirm the extracted dataset root."
        )
    splits = build_split_manifest(records, seed)
    split_by_image_id = {split["image_id"]: split["split"] for split in splits}
    for candidate in near_duplicate_candidates:
        candidate["left_split"] = split_by_image_id.get(candidate["left_image_id"])
        candidate["right_split"] = split_by_image_id.get(candidate["right_image_id"])
        candidate["crosses_split"] = (
            candidate["left_split"] is not None
            and candidate["right_split"] is not None
            and candidate["left_split"] != candidate["right_split"]
        )
    summary = summarize_dataset(
        records,
        splits,
        seed,
        near_duplicate_candidates=near_duplicate_candidates,
    )
    _write_jsonl(output_paths[0], records, replace)
    _write_jsonl(output_paths[1], splits, replace)
    _write_json(output_paths[2], summary, replace)
    _write_jsonl(output_paths[3], near_duplicate_candidates, replace)
    _write_text(output_paths[4], _split_distribution_svg(summary), replace)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a local image tree and create provenance-aware manifests and splits."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-duplicate-distance", type=int, default=4)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    summary = prepare_dataset(
        args.source,
        args.output_dir,
        args.seed,
        args.near_duplicate_distance,
        args.replace,
    )
    print(
        f"Scanned {summary['files_scanned']} image candidates: "
        f"{summary['included_images']} included, {summary['excluded_images']} excluded."
    )
    print(
        f"Exact duplicate groups: {summary['exact_duplicate_group_count']}; "
        f"heuristic near-duplicate candidates: "
        f"{summary['near_duplicate_candidate_pair_count']} pairs in "
        f"{summary['near_duplicate_candidate_group_count']} groups "
        f"({summary['near_duplicate_candidate_pairs_spanning_splits']} pairs span splits)."
    )
    print(json.dumps(summary["included_class_counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
