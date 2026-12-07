from eval.metrics import answer_metrics, classification_metrics, retrieval_metrics


def test_classification_metrics_include_top_k_confusions_and_class_support():
    report = classification_metrics(
        [
            {"actual": "paper", "ranked": ["paper", "plastic", "glass"]},
            {"actual": "plastic", "ranked": ["paper", "plastic", "glass"]},
            {"actual": "metal", "ranked": []},
        ],
        ["paper", "plastic", "metal"],
    )
    assert report["sample_count"] == 3
    assert report["top1_accuracy"] == 1 / 3
    assert report["top3_accuracy"] == 2 / 3
    assert report["per_class"]["paper"]["support"] == 1
    assert report["per_class"]["paper"]["predicted_count"] == 2
    assert report["confusion_matrix"]["plastic"]["paper"] == 1
    assert report["failed_inference_count"] == 1


def test_retrieval_metrics_measure_city_contamination_and_source_coverage():
    report = retrieval_metrics(
        [
            {
                "case_id": "bonn-1",
                "city": "bonn",
                "relevant_doc_ids": ["bonn-paper"],
            },
            {
                "case_id": "dus-1",
                "city": "duesseldorf",
                "relevant_doc_ids": ["dus-glass"],
            },
        ],
        {
            "bonn-1": [
                {
                    "doc_id": "bonn-paper",
                    "city": "bonn",
                    "source_url": "https://www.bonnorange.de/service",
                }
            ],
            "dus-1": [
                {
                    "doc_id": "bonn-paper",
                    "city": "bonn",
                    "source_url": "https://www.bonnorange.de/service",
                }
            ],
        },
    )
    assert report["recall_at_k"]["1"] == 0.5
    assert report["precision_at_k"]["1"] == 0.5
    assert report["mean_reciprocal_rank"] == 0.5
    assert report["official_source_coverage"] == 1
    assert report["cross_city_contamination_count"] == 1
    assert report["correct_city_filter_rate"] == 0.5


def test_answer_metrics_count_unsupported_routes_and_localization():
    report = answer_metrics(
        [
            {
                "expected": {
                    "route": "unknown",
                    "source_url": None,
                    "clarification_required": True,
                    "city": "bonn",
                    "language": "tr",
                },
                "actual": {
                    "route": "organic_waste",
                    "source_url": "https://www.bonnorange.de/service",
                    "clarification_needed": False,
                    "language": "de",
                    "evidence": [
                        {
                            "city": "duesseldorf",
                            "route": "organic_waste",
                        }
                    ],
                },
            }
        ]
    )
    assert report["route_accuracy"] == 0
    assert report["unsupported_recommendation_rate"] == 1
    assert report["cross_city_contamination_count"] == 1
    assert report["language_accuracy"] == 0
    assert report["clarification_accuracy"] == 0
