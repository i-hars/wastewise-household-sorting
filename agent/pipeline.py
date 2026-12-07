from __future__ import annotations

import logging
import re
from typing import Any

from agent.llm import LLMError, generate_grounded_explanation
from kb.routes import Route
from kb.schema import City, KnowledgeRecord
from rag.retriever import load_records, search
from service.config import get_settings

_LOGGER = logging.getLogger(__name__)
_LANGUAGE_MARKERS = {
    "tr": {
        "ve", "için", "nasıl", "nasil", "nereye", "atmaliyim", "atık",
        "cam", "kağıt", "cop", "çöp", "geri dönüşüm",
    },
    "de": {
        "der", "die", "das", "und", "für", "wie", "ich", "wohin", "damit",
        "entsorge", "entsorgen", "papier", "müll", "abfall",
    },
}
_CONDITION_MARKERS = {
    "dirty": {
        "de": {"verschmutzt", "dreckig", "verdreckt", "stark verunreinigt", "nicht leer", "gefüllt"},
        "en": {"dirty", "soiled", "heavily soiled", "not empty", "full"},
        "tr": {"kirli", "çok kirli", "boş değil", "dolu"},
    },
    "clean": {
        "de": {"sauber", "leer", "restentleert", "nicht verschmutzt"},
        "en": {"clean", "empty", "emptied", "not soiled"},
        "tr": {"temiz", "boş", "boşaltılmış"},
    },
    "hazardous": {
        "de": {"gefahrstoff", "öl", "benzin", "chemikalie", "kontaminiert"},
        "en": {"hazardous", "chemical", "oil", "gasoline", "contaminated"},
        "tr": {"tehlikeli", "kimyasal", "yağ", "benzin", "kirlenmiş"},
    },
    "not_packaging": {
        "de": {"trinkglas", "fensterglas", "spiegelglas", "kein verpackungsglas"},
        "en": {"drinking glass", "window glass", "mirror glass", "not packaging"},
        "tr": {"bardak", "pencere camı", "ayna camı", "ambalaj değil"},
    },
    "glass_packaging": {
        "de": {"glasflasche", "flasche", "einmachglas", "konservenglas"},
        "en": {"glass bottle", "bottle", "glass jar", "jar", "glass packaging"},
        "tr": {"cam şişe", "şişe", "cam kavanoz", "kavanoz", "cam ambalaj"},
    },
}
_LOCALIZED_CLARIFICATIONS = {
    "textile": {
        "de": "Sind die Textilien stark verschmutzt oder mit Gefahrstoffen verunreinigt?",
        "en": "Are the textiles heavily soiled or contaminated with hazardous substances?",
        "tr": "Tekstiller çok kirli mi veya tehlikeli maddelerle kirlenmiş mi?",
    },
    "packaging": {
        "de": "Ist es eine restentleerte Verpackung und nicht stark verschmutzt?",
        "en": "Is it an emptied package that is not heavily soiled?",
        "tr": "Ambalaj boşaltılmış ve çok kirli değil mi?",
    },
    "glass": {
        "de": "Ist es eine Glasverpackung wie eine Flasche oder ein Einmachglas, nicht Trink- oder Fensterglas?",
        "en": "Is it glass packaging such as a bottle or jar, rather than drinking or window glass?",
        "tr": "Bu, bardak veya pencere camı değil, şişe ya da kavanoz gibi bir cam ambalaj mı?",
    },
}
_EXPLANATIONS = {
    "de": "Die offizielle Quelle der Stadt stützt diese Entsorgungsroute für den beschriebenen Gegenstand. Beachten Sie die verlinkten Einzelheiten.",
    "en": "The city's official guidance supports this disposal route for the described item. Check the linked source for handling details.",
    "tr": "Belediyenin resmi bilgisi, tarif edilen ürün için bu atık yolunu destekliyor. Ayrıntılar için kaynak bağlantısını kontrol edin.",
}
_UNKNOWN_EXPLANATIONS = {
    "de": "In den geprüften offiziellen Quellen finde ich keine ausreichende Grundlage für eine sichere Zuordnung. Bitte nutzen Sie die städtische Abfallberatung.",
    "en": "The checked official sources do not provide enough evidence for a safe classification. Please consult the city's waste service.",
    "tr": "Kontrol edilen resmi kaynaklar güvenli bir sınıflandırma için yeterli bilgi sunmuyor. Lütfen belediyenin atık danışma birimine başvurun.",
}
_VISUAL_CATEGORY_NAMES = {
    "battery": {"de": "eine Batterie", "en": "a battery", "tr": "bir pil"},
    "electrical": {"de": "ein Elektrogerät", "en": "an electrical device", "tr": "elektrikli bir cihaz"},
    "glass_packaging": {"de": "eine Glasverpackung", "en": "glass packaging", "tr": "cam ambalaj"},
    "packaging": {"de": "eine Verpackung", "en": "packaging", "tr": "ambalaj"},
    "paper_cardboard": {"de": "Papier oder Pappe", "en": "paper or cardboard", "tr": "kağıt veya karton"},
    "organic": {"de": "Bioabfall", "en": "food waste", "tr": "organik atık"},
    "textiles": {"de": "Textilien", "en": "textiles", "tr": "tekstiller"},
    "bulky": {"de": "Sperrmüll", "en": "bulky waste", "tr": "iri hacimli atık"},
}


def detect_language(text: str, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    lowered = text.casefold()
    tokens = set(re.findall(r"[^\W_]+", lowered, re.UNICODE))
    if any(char in lowered for char in "ığüşöç"):
        return "tr"
    if tokens & _LANGUAGE_MARKERS["tr"]:
        return "tr"
    if tokens & _LANGUAGE_MARKERS["de"] or any(char in lowered for char in "äöüß"):
        return "de"
    return "en"


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def _condition(category: str, query: str) -> str | None:
    lowered = query.casefold()
    if category == "textile" and any(
        _contains_phrase(lowered, phrase)
        for phrase in ("not dirty", "not soiled", "nicht verschmutzt", "nicht dreckig", "kirli değil")
    ):
        return "clean"
    priority = ("hazardous", "dirty")
    if category == "glass":
        priority = ("hazardous", "not_packaging", "glass_packaging")
    elif category == "packaging":
        priority = ("hazardous", "not_packaging", "dirty")
    for condition in priority:
        if any(
            _contains_phrase(lowered, marker)
            for markers in _CONDITION_MARKERS[condition].values()
            for marker in markers
        ):
            return condition
    clean_markers = _CONDITION_MARKERS["clean"]
    if category == "textile" and any(
        _contains_phrase(lowered, marker)
        for markers in clean_markers.values()
        for marker in markers
    ):
        return "clean"
    if category == "packaging" and any(
        _contains_phrase(lowered, marker)
        for marker in ("empty", "emptied", "leer", "restentleert", "boş", "boşaltılmış")
    ):
        return "clean"
    return None


def _category(record: KnowledgeRecord) -> str | None:
    if "textile" in record.doc_id:
        return "textile"
    if "glass" in record.doc_id:
        return "glass"
    if "packaging" in record.doc_id:
        return "packaging"
    return None


def _conditional_record(record: KnowledgeRecord, condition: str) -> KnowledgeRecord | None:
    category = _category(record)
    if not category:
        return None
    condition_ids = {
        ("textile", "dirty"): f"{'dus' if record.city == 'duesseldorf' else 'bonn'}-textiles-soiled",
        ("packaging", "dirty"): "bonn-packaging-not-acceptable",
        ("packaging", "not_packaging"): "bonn-nonpackaging-residual",
        ("glass", "not_packaging"): "bonn-glass-nonpackaging-residual",
    }
    doc_id = condition_ids.get((category, condition))
    if not doc_id:
        return None
    return next(
        (
            candidate
            for candidate in load_records()
            if candidate.doc_id == doc_id and candidate.city == record.city and candidate.verified
        ),
        None,
    )


def _clarification(record: KnowledgeRecord, language: str) -> str:
    category = _category(record)
    if category:
        return _LOCALIZED_CLARIFICATIONS[category][language]
    return record.clarification or _LOCALIZED_CLARIFICATIONS["packaging"][language]


def _choose_record(hits: list[dict[str, Any]]) -> KnowledgeRecord | None:
    relevant_hits = [hit for hit in hits if hit.get("lexical_match", True)]
    if not relevant_hits:
        return None
    first: KnowledgeRecord = relevant_hits[0]["record"]
    if len(relevant_hits) > 1:
        second: KnowledgeRecord = relevant_hits[1]["record"]
        if first.route != second.route and relevant_hits[0]["score"] == relevant_hits[1]["score"]:
            return None
    return first


def _identify_item(
    question: str,
    record: KnowledgeRecord,
    candidate: dict[str, Any] | None,
) -> str:
    if candidate:
        return str(candidate["label"])
    normalized_question = " ".join(re.findall(r"[^\W_]+", question.casefold(), re.UNICODE))
    matching_terms = [
        term
        for term in record.item_terms
        if _contains_phrase(normalized_question, " ".join(re.findall(r"[^\W_]+", term.casefold(), re.UNICODE)))
    ]
    if matching_terms:
        return max(matching_terms, key=len)
    return record.title


def _evidence(record: KnowledgeRecord) -> dict[str, Any]:
    return {
        "doc_id": record.doc_id,
        "city": record.city,
        "title": record.title,
        "source_name": record.source_name,
        "source_url": str(record.source_url),
        "excerpt": record.excerpt,
        "route": record.route,
        "verified": record.verified,
    }


def _candidate_name(candidate: dict[str, Any], language: str) -> str:
    category = candidate.get("category")
    if category in _VISUAL_CATEGORY_NAMES:
        return _VISUAL_CATEGORY_NAMES[category][language]
    return str(candidate["label"])


def _turkish_question_particle(phrase: str) -> str:
    vowels = {
        "a": "mı",
        "ı": "mı",
        "o": "mu",
        "u": "mu",
        "e": "mi",
        "i": "mi",
        "ö": "mü",
        "ü": "mü",
    }
    last_vowel = next(
        (character for character in reversed(phrase.casefold()) if character in vowels),
        "i",
    )
    return vowels[last_vowel]


async def answer_question(
    *,
    question: str,
    city: City,
    language: str = "auto",
    image_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    candidates = image_candidates or []
    lang = detect_language(question or (candidates[0] if candidates else {}).get("label", ""), language)
    if not question.strip() and not candidates:
        return {
            "item": "unknown",
            "route": Route.UNKNOWN,
            "explanation": _UNKNOWN_EXPLANATIONS[lang],
            "source_url": None,
            "evidence": [],
            "clarification_needed": False,
            "clarification_question": None,
            "language": lang,
            "usage": None,
        }

    hits = search(question.strip(), city, limit=5) if question.strip() else []
    chosen_candidate: dict[str, Any] | None = None
    record = _choose_record(hits)
    if record is None and candidates:
        if candidates[0].get("category") == "unknown":
            return {
                "item": "unknown",
                "route": Route.UNKNOWN,
                "explanation": _UNKNOWN_EXPLANATIONS[lang],
                "source_url": None,
                "evidence": [],
                "clarification_needed": False,
                "clarification_question": None,
                "language": lang,
                "usage": None,
            }
        candidate_records: list[tuple[dict[str, Any], KnowledgeRecord]] = []
        seen_routes: set[Route] = set()
        for candidate in candidates:
            if candidate.get("category") == "unknown":
                continue
            candidate_hits = search(str(candidate["label"]), city, limit=5)
            candidate_record = _choose_record(candidate_hits)
            if candidate_record and candidate_record.route not in seen_routes:
                candidate_records.append((candidate, candidate_record))
                seen_routes.add(candidate_record.route)
        if len(candidate_records) > 1:
            first_candidate, first_record = candidate_records[0]
            second_candidate, second_record = candidate_records[1]
            left = _candidate_name(first_candidate, lang)
            right = _candidate_name(second_candidate, lang)
            question_templates = {
                "de": f"Ist es {left} oder {right}?",
                "en": f"Is the item {left} or {right}?",
                "tr": (
                    f"Bu {left} {_turkish_question_particle(left)}, yoksa "
                    f"{right} {_turkish_question_particle(right)}?"
                ),
            }
            evidence = [_evidence(first_record), _evidence(second_record)]
            return {
                "item": "unknown",
                "route": Route.UNKNOWN,
                "explanation": _UNKNOWN_EXPLANATIONS[lang],
                "source_url": str(first_record.source_url),
                "evidence": evidence,
                "clarification_needed": True,
                "clarification_question": question_templates[lang],
                "language": lang,
                "usage": None,
            }
        if candidate_records:
            chosen_candidate, record = candidate_records[0]
            hits = search(str(chosen_candidate["label"]), city, limit=5)

    if record is None:
        item = (candidates[0]["label"] if candidates else question.strip()[:160]) or "unknown"
        return {
            "item": item or "unknown",
            "route": Route.UNKNOWN,
            "explanation": _UNKNOWN_EXPLANATIONS[lang],
            "source_url": None,
            "evidence": [],
            "clarification_needed": False,
            "clarification_question": None,
            "language": lang,
            "usage": None,
        }

    item = _identify_item(question, record, chosen_candidate)
    category = _category(record)
    if "nonpackaging" in record.doc_id:
        condition = "not_packaging"
    elif category:
        condition = _condition(category, question.strip())
    else:
        condition = None
    if category and condition in {"dirty", "not_packaging"}:
        conditional = _conditional_record(record, condition)
        if conditional:
            record = conditional
            category = _category(record)
    evidence = [_evidence(record)]
    if category and condition is None:
        return {
            "item": item,
            "route": Route.UNKNOWN,
            "explanation": _UNKNOWN_EXPLANATIONS[lang],
            "source_url": str(record.source_url),
            "evidence": evidence,
            "clarification_needed": True,
            "clarification_question": _clarification(record, lang),
            "language": lang,
            "usage": None,
        }
    if condition == "hazardous":
        return {
            "item": item,
            "route": Route.UNKNOWN,
            "explanation": _UNKNOWN_EXPLANATIONS[lang],
            "source_url": str(record.source_url),
            "evidence": evidence,
            "clarification_needed": False,
            "clarification_question": None,
            "language": lang,
            "usage": None,
        }
    if condition in {"dirty", "not_packaging"} and record.route != Route.RESIDUAL_WASTE:
        return {
            "item": item,
            "route": Route.UNKNOWN,
            "explanation": _UNKNOWN_EXPLANATIONS[lang],
            "source_url": str(record.source_url),
            "evidence": evidence,
            "clarification_needed": False,
            "clarification_question": None,
            "language": lang,
            "usage": None,
        }

    explanation = _EXPLANATIONS[lang]
    usage = None
    settings = get_settings()
    if settings.answer_use_gemini:
        try:
            explanation, token_usage = await generate_grounded_explanation(
                item=record.title,
                city=city,
                language=lang,
                route=record.route,
                source_url=str(record.source_url),
                evidence=record.excerpt,
            )
            usage = {"model": settings.gemini_model, **token_usage}
        except LLMError:
            _LOGGER.warning(
                "Gemini explanation failed validation or availability checks; using fixed translation.",
                exc_info=True,
            )
            explanation = _EXPLANATIONS[lang]

    return {
        "item": item,
        "route": record.route,
        "explanation": explanation,
        "source_url": str(record.source_url),
        "evidence": evidence,
        "clarification_needed": False,
        "clarification_question": None,
        "language": lang,
        "usage": usage,
    }


