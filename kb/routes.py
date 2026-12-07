from enum import StrEnum


class Route(StrEnum):
    RESIDUAL_WASTE = "residual_waste"
    ORGANIC_WASTE = "organic_waste"
    PAPER_CARDBOARD = "paper_cardboard"
    PACKAGING_RECYCLABLES = "packaging_recyclables"
    GLASS = "glass"
    TEXTILES = "textiles"
    ELECTRICAL_WASTE = "electrical_waste"
    HAZARDOUS_WASTE = "hazardous_waste"
    BULKY_WASTE = "bulky_waste"
    DEPOSIT_RETURN = "deposit_return"
    REUSE_DONATION = "reuse_donation"
    UNKNOWN = "unknown"


ROUTE_LABELS: dict[Route, dict[str, str]] = {
    Route.RESIDUAL_WASTE: {
        "de": "Restmüll",
        "en": "Residual waste",
        "tr": "Evsel atık",
    },
    Route.ORGANIC_WASTE: {
        "de": "Bioabfall",
        "en": "Organic waste",
        "tr": "Organik atık",
    },
    Route.PAPER_CARDBOARD: {
        "de": "Altpapier",
        "en": "Paper and cardboard",
        "tr": "Kağıt ve karton",
    },
    Route.PACKAGING_RECYCLABLES: {
        "de": "Verpackungen (Wertstofftonne/Gelbe Tonne)",
        "en": "Packaging and recyclables",
        "tr": "Ambalaj ve geri dönüştürülebilirler",
    },
    Route.GLASS: {"de": "Altglascontainer", "en": "Glass collection", "tr": "Cam kumbarası"},
    Route.TEXTILES: {
        "de": "Altkleidersammlung",
        "en": "Textile collection",
        "tr": "Tekstil toplama",
    },
    Route.ELECTRICAL_WASTE: {
        "de": "Elektroschrottsammlung",
        "en": "Electrical waste collection",
        "tr": "Elektronik atık toplama",
    },
    Route.HAZARDOUS_WASTE: {
        "de": "Getrennte Batterie- und Schadstoffsammlung",
        "en": "Separate battery and hazardous-waste collection",
        "tr": "Ayrı pil ve tehlikeli atık toplama",
    },
    Route.BULKY_WASTE: {
        "de": "Sperrmüll",
        "en": "Bulky waste collection",
        "tr": "Hacimli atık",
    },
    Route.DEPOSIT_RETURN: {
        "de": "Rückgabe im Handel",
        "en": "Return to retailer",
        "tr": "Satış noktasına iade",
    },
    Route.REUSE_DONATION: {
        "de": "Weiterverwendung oder Spende",
        "en": "Reuse or donation",
        "tr": "Yeniden kullanım veya bağış",
    },
    Route.UNKNOWN: {
        "de": "Noch nicht sicher bestimmbar",
        "en": "Unresolved",
        "tr": "Henüz belirlenemedi",
    },
}

CANONICAL_ROUTES = tuple(route.value for route in Route)

