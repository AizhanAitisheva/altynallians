"""Multilingual (EN / RU / KY) domain lexicon.

Terms are word-initial stems: a term matches when it occurs at the start of a
word in the normalised text (so "лиценз" matches "лицензию", but "кар " with a
trailing space matches only the separate word "кар", not "карьер").
The lexicon is intentionally explicit so that every score can be traced back
to the exact terms that produced it.
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=4096)
def _compile(term: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(term))


def find_terms(text_norm: str, terms) -> list[str]:
    """Return the terms (from an iterable or dict) that occur in normalised text."""
    return [t for t in terms if _compile(t).search(text_norm)]


# ---------------------------------------------------------------------------
# Relevance: business topic groups. A text must hit business topics (not just
# a generic word) to be considered relevant.
# ---------------------------------------------------------------------------
TOPIC_GROUPS: dict[str, list[str]] = {
    "mining": ["mining", "mine ", "mines ", "miner", "gold mine", "deposit", "ore ", "ore-", "open-pit",
               "underground", "drilling", "quarrying", "рудник", "горнодобыва", "золотодобыва",
               "месторожден", "недропольз", "тоо-кен", "кен ", "jeruy", "джеруй", "alliance altyn"],
    "gold_market": ["gold price", "gold prices", "price of gold", "bullion", "gold demand", "demand for gold",
                    "spot gold", "safe-haven", "gold rebound", "gold climb", "gold extend", "gold rose",
                    "gold fell", "gold production", "цена на золото", "золото", "золот", "алтындын"],
    "regulation": ["royalty", "роялти", "licen", "лиценз", "tax ", "tax rate", "налог", "subsoil", "law ",
                   "законопроект", "закон ", "закон о", "мыйзам", "regulation", "rules", "certification",
                   "permit", "cabinet of ministers", "кабинет министров", "jogorku kenesh", "жогорку кенеш",
                   "parliament", "ministry", "министерств", "өкмөт", "правительств", "government"],
    "energy": ["electricity", "электроэнерг", "электросет", "электроснабж", "tariff", "тариф", "power outage",
               "outage", "grid", "reservoir", "toktogul", "hydropower", "energy"],
    "equipment": ["equipment", "spare part", "excavator", "haul truck", "оборудован", "запчаст", "explosive",
                  "machinery", "drilling rig"],
    "logistics": ["customs", "border", "delivery", "deliveries", "cargo", "freight", "road", "pass ",
                  "перевал", "трасс", "дорог", "жол", "ашуу", "логист", "transport", "import"],
    "natural": ["snow", "снег", "кар ", "avalanche", "лавин", "earthquake", "землетряс", "mudflow", "сель",
                "landslide", "оползн", "drought", "river flow", "flood", "extreme cold", "weather service",
                "мороз", "water availability"],
    "labor": ["labor", "labour", "wage", "salar", "migration", "миграц", "workers", "трудоустр", "employment",
              "vocational", "recruitment", "local hiring", "jobs", "mechanics"],
    "community": ["residents", "жител", "community", "village", "protest", "social investment", "memorandum",
                  "тургун", "айыл", "блокад", "перекрыть"],
    "environment": ["environmental", "tailings", "pollution", "экологи", "айлана-чөйрө", "булга"],
    "technology": ["ransomware", "scada", "cyber", "automation", "artificial intelligence", "ore sorting",
                   "battery-electric", "phishing", "malware", "it systems"],
    "macro": ["exchange rate", "курс доллара", "курс", "policy rate", "inflation", "diesel", "fuel", "топлив",
              "reagent", "cyanide", "реагент", "national bank", "национальный банк", "som "],
}
LOCATION_TERMS = ["national bank", "национальный банк", "kyrgyz", "кыргыз", "talas", "талас", "otmok", "отмок", "өтмөк", "bishkek", "бишкек",
                  "central asia", "jeruy", "джеруй", "toktogul"]
NEGATIVE_CONTEXT = ["football", "match ", "boxer", "medal", "championship", "restaurant", "menu", "actor",
                    "celebrity", "engagement", "fashion", "film festival", "documentary", "smartphone",
                    "shopping mall", "cinema", "broadcasting", "concert", "recipe"]

# ---------------------------------------------------------------------------
# Risk categories: term -> weight. Raw category score = sum of distinct term
# weights (+ amplifiers), capped at 5 and rounded to an integer.
# ---------------------------------------------------------------------------
CATEGORY_TERMS: dict[str, dict[str, float]] = {
    "economic": {
        "gold price": 2, "gold prices": 0.5, "price of gold": 2, "bullion": 1.5, "spot gold": 1, "gold rose": 1,
        "gold demand": 1, "demand for gold": 1.5, "investment demand": 1, "mining stocks": 1, "shares": 0.5,
        "gold rebound": 1.5, "gold extend": 1.5, "gold climb": 1.5, "gold fell": 1.5,
        "exchange rate": 1.5, "курс доллара": 2, "курс": 0.5, "som ": 0.5, "сом": 0.5,
        "tax": 1.5, "royalty": 2.5, "роялти": 2.5, "налог": 1.5, "tariff": 1.5, "тариф": 1.5,
        "inflation": 1, "policy rate": 1.5, "cost of borrowing": 1, "diesel": 1.5, "fuel": 1, "топлив": 1,
        "price": 0.5, "prices": 0.5, "cost": 0.5, "wage": 1, "salar": 1, "reagent": 1.5, "cyanide": 1,
        "spare part": 1, "customs": 0.5, "sanction": 1, "penalt": 0.5, "айып": 0.5, "output": 0.5,
        "production": 0.5, "интервенц": 0.5,
    },
    "political": {
        "law ": 1.5, "законопроект": 1.5, "закон ": 1.5, "закон о": 1.5, "мыйзам": 1.5, "licen": 2, "лиценз": 2,
        "cabinet": 1.5, "кабинет": 1.5, "government": 1, "правительств": 1, "өкмөт": 1, "parliament": 1.5,
        "jogorku kenesh": 1.5, "жогорку кенеш": 1.5, "president": 1, "президент": 1, "ministry": 1,
        "министерств": 1, "regulation": 1, "rules": 1, "certification": 1, "permit": 1, "restriction on the import": 1,
        "sanction": 1.5, "agreed": 0.5, "kazakhstan": 0.5, "draft": 0.5, "royalty": 1, "роялти": 1,
        "national bank": 0.5, "национальный банк": 0.5, "protest": 1, "митинг": 1, "authorities": 0.5,
        "отозвать": 1.5, "отзыв": 1, "талаптар": 1,
    },
    "social": {
        "residents": 1.5, "жител": 1.5, "тургун": 1.5, "community": 1.5, "village": 1, "айыл": 1,
        "protest": 2, "митинг": 2, "блокад": 2, "перекрыть": 1.5, "employment": 1.5, "трудоустр": 1.5,
        "jobs": 1.5, "local hiring": 1.5, "labor": 1.5, "labour": 1.5, "migration": 1.5, "миграц": 1.5,
        "wage": 1, "salar": 1, "workers": 1, "shortage of qualified": 1, "recruitment": 1, "vocational": 1.5,
        "social investment": 1.5, "memorandum": 0.5, "mechanics": 0.5,
    },
    "technological": {
        "equipment": 1.5, "оборудован": 1.5, "spare part": 1.5, "запчаст": 1.5, "excavator": 1,
        "haul truck": 1, "explosive": 1.5, "electricity": 1.5, "электроэнерг": 1.5, "электросет": 1.5,
        "электроснабж": 1, "power outage": 2, "outage": 1.5, "grid": 1, "backup power": 0.5,
        "ransomware": 2.5, "scada": 1.5, "cyber": 2, "malware": 1.5, "phishing": 1.5, "it systems": 1,
        "automation": 1, "artificial intelligence": 1, "ore sorting": 1, "technology": 1, "battery-electric": 1.5,
        "drilling rig": 1, "remote-controlled": 1, "road": 1, "дорог": 1, "трасс": 1, "жол": 1, "pass ": 0.5,
        "перевал": 1, "ашуу": 1, "freight": 1, "грузов": 0.5, "транспорт": 0.5, "унаа": 0.5, "logistics": 1,
        "delivery": 1, "deliveries": 1, "hydropower": 1, "reservoir": 0.5, "processing plant": 0.5,
    },
    "natural": {
        "snow": 2, "снег": 2, "кар ": 2, "avalanche": 2, "лавин": 2, "earthquake": 2, "землетряс": 2,
        "magnitude": 0.5, "mudflow": 2, "сель": 2, "landslide": 1.5, "оползн": 1.5, "drought": 2,
        "river flow": 1.5, "water level": 1, "reservoir": 1, "snowpack": 1, "extreme cold": 2, "мороз": 1.5,
        "minus": 0.5, "weather": 1, "flood": 2, "паводк": 2, "environmental": 1, "экологи": 1,
        "pollution": 1.5, "tailings": 1, "айлана-чөйрө": 1, "булга": 1, "water availability": 1.5, "slopes": 0.5,
    },
}
SEVERITY_TERMS = {
    "halt": 1, "disrupt": 1, "shortage": 1, "deficit": 1, "дефицит": 1, "closed": 1, "закрыт": 1,
    "ban ": 1, "restrict": 1, "огранич": 1, "чектөө": 1, "sanction": 1, "protest": 1, "блокад": 1,
    "revoke": 1, "отозвать": 1, "record": 0.5, "20%": 0.5, "third reading": 1, "подписал": 1,
    "state of emergency": 2, "casualties of": 2, "collapse": 2,
}
PROXIMITY_TERMS = ["talas", "талас", "otmok", "отмок", "өтмөк", "jeruy", "джеруй", "alliance altyn"]

# ---------------------------------------------------------------------------
# Direction (company perspective): regex pattern -> polarity weight.
# Patterns are evaluated on normalised text (lower case, no punctuation).
# ---------------------------------------------------------------------------
GOLD = r"(gold|bullion|золот|алтын)"
UP = r"(ris|rose|climb|rally|rallie|rebound|record high|near its record|near record|nears record|new record|to a record|supported|supporting|boost)"
DOWN = r"(fell|fall|slip|drop|declin|plunge|slump)"
INCREASE = r"(increas|rais|повышен|повыси|увелич|көбөйт|hike)"
COST_ITEMS = r"(royalt|роялти|tax|налог|tariff|тариф|penalt|айып|штраф)"
INPUTS = r"(diesel|fuel|топлив|reagent|cyanide|реагент|цианид)"

DIRECTION_PATTERNS: list[tuple[str, float, str]] = [
    # (regex, polarity, human-readable reason)
    (GOLD + r".{0,60}" + UP, 2.0, "цена золота растёт — выручка выше"),
    (UP + r".{0,30}" + GOLD + r" price", 1.0, "цена золота растёт — выручка выше"),
    (GOLD + r".{0,60}" + DOWN, -2.0, "цена золота падает — выручка ниже"),
    (r"(mining stocks|shares of gold mining).{0,40}(rise|rose)", 1.0, "рынок позитивно оценивает золотодобытчиков"),
    (INCREASE + r".{0,40}" + COST_ITEMS, -2.5, "растут налоги, тарифы или штрафы"),
    (COST_ITEMS + r".{0,25}" + INCREASE, -1.5, "растут налоги, тарифы или штрафы"),
    (r"(увеличит нагрузку|increase the burden)", -1.0, "растёт нагрузка на недропользователей"),
    (INPUTS + r".{0,60}(rose|rise|raised|up |increas|higher)", -2.0, "дорожают топливо, реагенты или материалы"),
    (r"(raised prices|raises prices|higher transport and energy costs)", -1.0, "дорожают топливо, реагенты или материалы"),
    (r"(wage|salar|зарплат).{0,40}(rose|rise|up |increas)", -1.5, "растут расходы на персонал"),
    (r"salary costs", -1.0, "растут расходы на персонал"),
    (r"(outage|отключен|blackout)", -1.5, "перебои с электроэнергией"),
    (r"(deficit|дефицит)", -1.5, "дефицит / нехватка"),
    (r"shortage", -1.5, "нехватка ресурсов"),
    (r"(restrict|огранич|чектөө)", -1.5, "ограничения на работу или транспорт"),
    (r"(closed|закрыт|halted|halting|suspend)", -1.5, "закрытие или остановка"),
    (r"(snowfall|снегопад|кар жаа|heavy snow|из-за снега)", -1.0, "неблагоприятная зимняя погода"),
    (r"(avalanche|лавин|extreme cold|угроз)", -1.0, "природная угроза"),
    (r"(ransomware|phishing|malware|attack)", -1.5, "киберугроза"),
    (r"disrupt", -1.5, "сбой в работе"),
    (r"(protest|блокад|перекры|митинг)", -1.5, "напряжённость с местными жителями"),
    (r"demanding", -0.5, "требования местных жителей"),
    (r"(sanction)", -1.5, "санкции мешают поставкам"),
    (r"(delay|longer delivery times|delivery times .{0,20}increased)", -1.5, "задержки поставок"),
    (r"(tighten|ужесточ|new environmental rules|жаңы экологиялык талаптар)", -1.0, "ужесточение требований"),
    (r"(additional permits)", -0.5, "дополнительная бюрократия"),
    (r"(raised the policy rate|raises policy rate|cost of borrowing)", -1.0, "кредиты дорожают"),
    (r"(отозвать|revoke)", -2.0, "возможный отзыв лицензии"),
    (r"(below the long-term average|below average|below-normal|reduced river flow)", -1.5, "меньше воды"),
    (r"(migration .{0,30}increased|difficulties with recruitment)", -1.0, "сложнее найти работников"),
    (r"(supply constraints)", -1.0, "перебои с поставками"),
    # positive
    (r"(reopened|resumed|restored)", 1.5, "доступ или работа восстановлены"),
    (r"(agreed|agreement|memorandum|договоренност|signed)", 1.0, "достигнута договорённость"),
    (r"(welcomed|constructive|конструктивн)", 1.0, "позитивная реакция сторон"),
    (r"(simplify|shorten delivery)", 1.5, "логистика упрощается"),
    (r"(reduced energy|reduc\w* energy consumption|improved recovery|cutting diesel|reduced accident|improving productivity|successfully tested)", 1.5, "рост эффективности или безопасности"),
    (r"(опроверг|denied)", 3.0, "официальное опровержение слухов"),
    (r"(сохраняются|remain valid)", 1.0, "лицензии сохраняются"),
    (r"(without major findings)", 1.5, "проверка прошла без серьёзных замечаний"),
    (r"vocational training", 1.5, "больше обученных кадров"),
    (r"reduce the shortage", 1.5, "нехватку кадров начали решать"),
    (r"(as low|low risk|stable slopes)", 1.5, "низкий природный риск"),
    (r"(модернизац|повысит надежность|improve reliability)", 1.5, "инфраструктура становится надёжнее"),
]
NEUTRAL_MARKERS = [r"unchanged", r"(remained|were|was|is) stable", r"stable against", r"no damage", r"in line with", r"без изменений", r"стабил"]
FX_PATTERN = r"(exchange rate|курс доллара|курс сома|usd/kgs)"

# Event horizon (half-life class)
HORIZON_TERMS = {
    "regulatory": ["royalty", "роялти", "licen", "лиценз", "law ", "закон", "законопроект", "мыйзам",
                   "tariffs by", "тарифов", "tariff", "certification", "rules", "талаптар", "tax"],
    "weather": ["snow", "снег", "кар ", "avalanche", "лавин", "extreme cold", "weather", "мороз"],
    "market": ["gold price", "gold prices", "gold rose", "gold rebound", "gold extend", "spot gold", "bullion",
               "exchange rate", "курс", "diesel", "policy rate", "prices", "mining stocks"],
    "technology": ["technology", "automation", "artificial intelligence", "battery-electric", "drilling rig",
                   "ore sorting"],
    "social": ["protest", "residents", "жител", "labor", "labour", "migration", "salar", "wage", "vocational",
               "community", "трудоустр"],
}

# Geographic / organisational scope -> direct impact coefficient key
SCOPE_TERMS = {
    "company": ["jeruy", "джеруй", "alliance altyn", "альянс алтын"],
    "talas": ["talas", "талас", "otmok", "отмок", "өтмөк"],
    "national": ["kyrgyz", "кыргыз", "bishkek", "бишкек", "national bank", "национальный банк", "cabinet",
                 "кабинет", "жогорку", "jogorku", "government", "правительств", "өкмөт", "президент",
                 "president", "ministry", "министерств", "мчс", "сом", "som "],
    "regional": ["central asia", "kazakhstan", "eaeu", "еаэс", "центральной азии", "russia"],
    "global": ["global", "world", "central banks", "dollar", "spot gold", "gold price", "gold prices",
               "international", "gold demand", "demand for gold"],
}

# Link between news topics and external indicators (double-counting control).
# Only news describing an already *measured* change is linked.
INDICATOR_LINKS = {
    "gold_price": [GOLD + r".{0,60}(" + UP[1:-1] + "|" + DOWN[1:-1] + ")"],
    "usd_kgs": [FX_PATTERN],
    "diesel_price": [r"diesel fuel prices .{0,40}rose", r"diesel .{0,20}price"],
    "road_access": [r"(road|дорог|трасс|жол|перевал|pass).{0,80}(restrict|огранич|чектөө|closed|закрыт|reopened)",
                    r"(restrict|огранич|чектөө|closed|закрыт|reopened).{0,80}(road|дорог|трасс|жол|перевал|pass)"],
    "river_flow": [r"(reservoir|river flow|water level)"],
}

# Cross-language concepts for event fingerprints / duplicate detection
CONCEPTS = {
    "snowfall": ["snow", "снег", "кар жаа", "катуу кар"],
    "road_restriction": ["restrict", "огранич", "чектөө", "closed", "закрыт", "halted"],
    "mountain_road": ["mountain road", "road", "дорог", "трасс", "жол", "перевал", "pass ", "ашуу"],
    "talas": ["talas", "талас"],
    "otmok": ["otmok", "отмок", "өтмөк"],
    "royalty": ["royalty", "роялти"],
    "law": ["law ", "закон", "мыйзам", "законопроект"],
    "gold_price": ["gold price", "gold prices", "золот", "bullion", "spot gold"],
    "gold_record": ["record", "рекорд"],
    "central_banks": ["central bank", "центробанк"],
    "electricity_tariff": ["electricity tariff", "tariffs for industrial", "тариф"],
    "electricity": ["electricity", "электроэнерг"],
    "twenty_pct": ["20%", "20 "],
    "industrial": ["industrial", "промышлен"],
    "january": ["january", "январ"],
    "licence": ["licen", "лиценз"],
    "protest": ["protest", "блокад", "митинг"],
    "local_jobs": ["jobs", "трудоустр", "local hiring", "employment"],
    "freight": ["freight", "грузов", "оор жүк"],
}
