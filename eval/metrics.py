from __future__ import annotations

from collections import Counter
from typing import Any


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def classification_metrics(
    samples: list[dict[str, Any]],
    categories: list[str],
) -> dict[str, Any]:
    confusion = {actual: {predicted: 0 for predicted in categories} for actual in categories}
    class_counts = {category: {"tp": 0, "predicted": 0, "support": 0} for category in categories}
    top1_correct = 0
    top3_correct = 0
    for sample in samples:
        actual = sample["actual"]
        ranked = sample.get("ranked", [])
        predicted = ranked[0] if ranked else None
        if actual not in class_counts:
            raise ValueError(f"Unknown ground-truth category: {actual}")
        if predicted is not None and predicted not in categories:
            raise ValueError(f"Unknown predicted category: {predicted}")
        class_counts[actual]["support"] += 1
        if predicted is not None:
            confusion[actual][predicted] += 1
            class_counts[predicted]["predicted"] += 1
            if predicted == actual:
                class_counts[actual]["tp"] += 1
                top1_correct += 1
        if actual in ranked[:3]:
            top3_correct += 1

    per_class: dict[str, dict[str, Any]] = {}
    for category, counts in class_counts.items():
        precision = _ratio(counts["tp"], counts["predicted"]) or 0.0
        recall = _ratio(counts["tp"], counts["support"]) or 0.0
        f1 = _ratio(2 * precision * recall, precision + recall) or 0.0
        per_class[category] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": counts["support"],
            "predicted_count": counts["predicted"],
        }

    total = len(samples)
    macro_f1 = (
        sum(metrics["f1"] for metrics in per_class.values()) / len(categories)
        if categories
        else 0.0
    )
    weighted_f1 = (
        sum(metrics["f1"] * metrics["support"] for metrics in per_class.values()) / total
        if total
        else 0.0
    )
    return {
        "sample_count": total,
        "top1_accuracy": _ratio(top1_correct, total),
        "top3_accuracy": _ratio(top3_correct, total),
        "macro_f1": macro_f1 if total else None,
        "weighted_f1": weighted_f1 if total else None,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "failed_inference_count": sum(not sample.get("ranked") for sample in samples),
    }


def retrieval_metrics(
    cases: list[dict[str, Any]],
    retrieved_by_case: dict[str, list[dict[str, Any]]],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    if not cases:
        return {
            "case_count": 0,
            "recall_at_k": {str(k): None for k in ks},
            "precision_at_k": {str(k): None for k in ks},
            "mean_reciprocal_rank": None,
            "official_source_coverage": None,
            "correct_city_filter_rate": None,
            "cross_city_contamination_count": 0,
            "no_result_count": 0,
        }

    recall_sums = Counter()
    precision_sums = Counter()
    reciprocal_rank_sum = 0.0
    source_covered = 0
    city_filtered = 0
    contamination_count = 0
    no_result_count = 0
    for case in cases:
        case_id = case["case_id"]
        city = case["city"]
        relevant = set(case["relevant_doc_ids"])
        hits = retrieved_by_case.get(case_id, [])
        hit_ids = [hit["doc_id"] for hit in hits]
        if not hits:
            no_result_count += 1
        reciprocal_rank_sum += next(
            (1 / rank for rank, doc_id in enumerate(hit_ids, start=1) if doc_id in relevant),
            0.0,
        )
        relevant_sources = set(case.get("relevant_source_urls", []))
        if relevant_sources:
            source_covered += int(
                any(hit.get("source_url") in relevant_sources for hit in hits)
            )
        else:
            source_covered += int(any(hit.get("source_url") for hit in hits))
        contaminated = any(hit.get("city") != city for hit in hits)
        contamination_count += int(contaminated)
        city_filtered += int(not contaminated)
        for k in ks:
            top_hits = hits[:k]
            matched = sum(hit["doc_id"] in relevant for hit in top_hits)
            recall_sums[k] += matched / len(relevant) if relevant else 0.0
            precision_sums[k] += matched / k

    denominator = len(cases)
    return {
        "case_count": denominator,
        "recall_at_k": {str(k): recall_sums[k] / denominator for k in ks},
        "precision_at_k": {str(k): precision_sums[k] / denominator for k in ks},
        "mean_reciprocal_rank": reciprocal_rank_sum / denominator,
        "official_source_coverage": source_covered / denominator,
        "correct_city_filter_rate": city_filtered / denominator,
        "cross_city_contamination_count": contamination_count,
        "no_result_count": no_result_count,
    }


def answer_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"case_count": 0}
    count = len(samples)
    route_correct = 0
    source_correct = 0
    grounded = 0
    resolved_count = 0
    clarification_correct = 0
    unknown_correct = 0
    unknown_expected_count = 0
    source_covered = 0
    unsupported = 0
    city_contamination = 0
    language_correct = 0

    for sample in samples:
        expected = sample["expected"]
        actual = sample["actual"]
        evidence = actual.get("evidence", [])
        route = actual.get("route")
        route_match = route == expected["route"]
        route_correct += int(route_match)
        source_correct += int(actual.get("source_url") == expected.get("source_url"))
        source_covered += int(bool(actual.get("source_url")))
        clarification_match = (
            actual.get("clarification_needed") is expected["clarification_required"]
        )
        clarification_correct += int(clarification_match)
        if expected["route"] == "unknown":
            unknown_expected_count += 1
        if route == expected["route"] == "unknown":
            unknown_correct += 1
        expected_city = expected["city"]
        contamination = any(item.get("city") != expected_city for item in evidence)
        city_contamination += int(contamination)
        resolved = route != "unknown"
        is_grounded = (
            not contamination
            and bool(evidence)
            and any(item.get("route") == route for item in evidence)
            and (not expected.get("source_url") or actual.get("source_url") == expected["source_url"])
        )
        if resolved:
            resolved_count += 1
            grounded += int(is_grounded)
        if (
            (expected["route"] == "unknown" or expected["clarification_required"])
            and resolved
        ) or (resolved and not is_grounded):
            unsupported += 1
        language_correct += int(actual.get("language") == expected["language"])

    return {
        "case_count": count,
        "route_accuracy": route_correct / count,
        "correct_source_rate": source_correct / count,
        "official_source_coverage": source_covered / count,
        "evidence_grounded_answer_rate": _ratio(grounded, resolved_count),
        "clarification_accuracy": clarification_correct / count,
        "unknown_case_accuracy": _ratio(unknown_correct, unknown_expected_count),
        "unsupported_recommendation_rate": unsupported / count,
        "cross_city_contamination_count": city_contamination,
        "language_accuracy": language_correct / count,
    }
