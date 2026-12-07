import asyncio
from types import SimpleNamespace

import pytest

import agent.pipeline as pipeline
from agent.llm import LLMError
from agent.pipeline import answer_question, detect_language
from kb.routes import CANONICAL_ROUTES, Route


def test_answer_uses_one_city_grounded_route():
    result = asyncio.run(
        answer_question(
            question="Where should a banana peel go?",
            city="duesseldorf",
            language="en",
        )
    )
    assert result["route"] == Route.ORGANIC_WASTE
    assert result["route"].value in CANONICAL_ROUTES
    assert result["item"] == "banana peel"
    assert result["source_url"] == "https://www.awista-kommunal.de/abfall-abc/obstrest"
    assert result["evidence"][0]["city"] == "duesseldorf"
    assert result["language"] == "en"


def test_missing_textile_condition_asks_one_question():
    result = asyncio.run(
        answer_question(
            question="How should I dispose of these clothes?",
            city="bonn",
            language="en",
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["clarification_needed"] is True
    assert result["clarification_question"]
    assert "?" in result["clarification_question"]
    assert result["evidence"][0]["city"] == "bonn"


def test_stained_textile_uses_city_supported_residual_route():
    result = asyncio.run(
        answer_question(
            question="These are heavily soiled clothes",
            city="bonn",
            language="en",
        )
    )
    assert result["route"] == Route.RESIDUAL_WASTE
    assert result["source_url"] == "https://www.bonnorange.de/service/privatpersonen/abfall-abc/alttextilien"
    assert result["clarification_needed"] is False


def test_generic_glass_question_asks_route_changing_clarification():
    result = asyncio.run(
        answer_question(question="Where do I dispose of glass?", city="bonn", language="en")
    )
    assert result["route"] == Route.UNKNOWN
    assert result["clarification_needed"] is True
    assert "bottle or jar" in result["clarification_question"]


def test_bonn_dirty_packaging_uses_official_residual_route():
    result = asyncio.run(
        answer_question(
            question="dirty packaging",
            city="bonn",
            language="en",
        )
    )
    assert result["route"] == Route.RESIDUAL_WASTE
    assert result["source_url"] == (
        "https://www.bonnorange.de/service/privatpersonen/abfall-abc/verkaufsverpackungen"
    )


def test_plastic_bottle_packaging_still_needs_empty_status():
    result = asyncio.run(
        answer_question(
            question="Where does plastic bottle packaging go?",
            city="bonn",
            language="en",
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["clarification_needed"] is True
    assert "emptied" in result["clarification_question"]


def test_dusseldorf_dirty_packaging_abstains_without_alternative_evidence():
    result = asyncio.run(
        answer_question(
            question="dirty packaging",
            city="duesseldorf",
            language="en",
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["clarification_needed"] is False
    assert result["source_url"] == "https://www.awista-kommunal.de/abfall-abc/kunststoffverpackung"


def test_glass_bottle_and_drinking_glass_have_distinct_supported_routes():
    bottle = asyncio.run(
        answer_question(question="glass bottle", city="bonn", language="en")
    )
    drinking_glass = asyncio.run(
        answer_question(question="drinking glass", city="bonn", language="en")
    )
    assert bottle["route"] == Route.GLASS
    assert drinking_glass["route"] == Route.RESIDUAL_WASTE


def test_bonn_nonpackaging_plastic_object_uses_supported_residual_route():
    result = asyncio.run(
        answer_question(question="plastic toy", city="bonn", language="en")
    )
    assert result["route"] == Route.RESIDUAL_WASTE


def test_insufficient_evidence_is_unresolved_without_a_fake_source():
    result = asyncio.run(
        answer_question(
            question="What should I do with a quantum flux widget?",
            city="duesseldorf",
            language="en",
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["source_url"] is None
    assert result["evidence"] == []


def test_language_detection_handles_german_turkish_and_english():
    assert detect_language("Nereye atmalıyım?", "auto") == "tr"
    assert detect_language("Wie entsorge ich Papier?", "auto") == "de"
    assert detect_language("Where does this go?", "auto") == "en"


def test_german_and_turkish_answers_keep_the_requested_language():
    german = asyncio.run(
        answer_question(question="Bananenschale", city="duesseldorf", language="de")
    )
    turkish = asyncio.run(
        answer_question(question="Cam şişe nereye atılır?", city="bonn", language="auto")
    )
    assert german["route"] == Route.ORGANIC_WASTE
    assert german["language"] == "de"
    assert "offizielle Quelle" in german["explanation"]
    assert turkish["route"] == Route.GLASS
    assert turkish["language"] == "tr"
    assert "Belediyenin resmi bilgisi" in turkish["explanation"]


def test_image_candidates_are_retrieval_hints_not_confidence_gated():
    result = asyncio.run(
        answer_question(
            question="",
            city="bonn",
            language="en",
            image_candidates=[
                {"category": "battery", "label": "a household battery", "score": 0.01}
            ],
        )
    )
    assert result["route"] == Route.HAZARDOUS_WASTE
    assert result["item"] == "a household battery"
    assert result["evidence"][0]["city"] == "bonn"


def test_unknown_visual_candidate_abstains_instead_of_matching_generic_text():
    result = asyncio.run(
        answer_question(
            question="",
            city="bonn",
            language="en",
            image_candidates=[
                {"category": "unknown", "label": "an unknown household waste item", "score": 0.6},
                {"category": "battery", "label": "a household battery", "score": 0.4},
            ],
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["source_url"] is None
    assert result["evidence"] == []
    assert result["clarification_needed"] is False


@pytest.mark.parametrize(
    ("city", "language", "expected_question"),
    [
        ("bonn", "en", "Is the item a battery or an electrical device?"),
        ("bonn", "de", "Ist es eine Batterie oder ein Elektrogerät?"),
        ("bonn", "tr", "Bu bir pil mi, yoksa elektrikli bir cihaz mı?"),
        ("duesseldorf", "en", "Is the item a battery or an electrical device?"),
        ("duesseldorf", "de", "Ist es eine Batterie oder ein Elektrogerät?"),
        ("duesseldorf", "tr", "Bu bir pil mi, yoksa elektrikli bir cihaz mı?"),
    ],
)
def test_image_candidates_with_conflicting_routes_ask_one_question(
    city, language, expected_question
):
    result = asyncio.run(
        answer_question(
            question="",
            city=city,
            language=language,
            image_candidates=[
                {"category": "battery", "label": "a household battery", "score": 0.4},
                {
                    "category": "electrical",
                    "label": "a small electrical appliance or electronic device",
                    "score": 0.39,
                },
            ],
        )
    )
    assert result["route"] == Route.UNKNOWN
    assert result["clarification_needed"] is True
    assert result["clarification_question"] == expected_question
    assert len(result["evidence"]) == 2
    assert all(entry["city"] == city for entry in result["evidence"])


def test_image_candidates_do_not_override_relevant_user_description():
    result = asyncio.run(
        answer_question(
            question="paper cardboard",
            city="bonn",
            language="en",
            image_candidates=[
                {"category": "battery", "label": "a household battery", "score": 0.99}
            ],
        )
    )
    assert result["route"] == Route.PAPER_CARDBOARD
    assert "battery" not in result["item"]


def test_gemini_failure_uses_deterministic_localized_explanation(monkeypatch):
    async def unavailable(**_kwargs):
        raise LLMError("Gemini quota unavailable")

    monkeypatch.setattr(pipeline, "generate_grounded_explanation", unavailable)
    monkeypatch.setattr(
        pipeline,
        "get_settings",
        lambda: SimpleNamespace(answer_use_gemini=True, gemini_model="gemini-test"),
    )
    result = asyncio.run(
        answer_question(question="paper cardboard", city="bonn", language="de")
    )
    assert result["route"] == Route.PAPER_CARDBOARD
    assert "offizielle Quelle" in result["explanation"]
    assert result["usage"] is None


@pytest.mark.parametrize(
    ("city", "question", "language"),
    [
        ("duesseldorf", "banana peel", "en"),
        ("duesseldorf", "Bananenschale", "de"),
        ("duesseldorf", "Muz kabuğu", "tr"),
        ("bonn", "banana peel", "en"),
        ("bonn", "Bananenschale", "de"),
        ("bonn", "Muz kabuğu", "tr"),
    ],
)
def test_multilingual_city_answers_use_only_selected_city(city, question, language):
    result = asyncio.run(
        answer_question(question=question, city=city, language=language)
    )
    assert result["route"] == Route.ORGANIC_WASTE
    assert result["language"] == language
    assert result["evidence"]
    assert all(entry["city"] == city for entry in result["evidence"])

