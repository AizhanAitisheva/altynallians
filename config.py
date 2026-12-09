"""Central configuration of the Alliance Altyn External Impact Intelligence system.

Every coefficient used by the analytical engine lives here so that it can be
reviewed, changed and stored together with each analysis run. All numeric
values are INITIAL EXPERT ASSUMPTIONS: they must be validated against historical
data and the judgement of the responsible business specialists before the
index is used for real decisions.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional .env support without a hard dependency
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:  # pragma: no cover
    pass

MODEL_VERSION = "1.2.0"  # 1.2: MVP по ТЗ (7 страниц, соцсети, погода, обратная связь)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTBOX_DIR = DATA_DIR / "outbox"
DB_PATH = Path(os.getenv("AA_DB_PATH", str(DATA_DIR / "alliance_altyn.db")))
SAMPLE_NEWS = DATA_DIR / "sample_news.csv"
SAMPLE_INDICATORS = DATA_DIR / "sample_indicators.csv"
SAMPLE_SOCIAL = DATA_DIR / "sample_social.csv"
SAMPLE_FORECAST = DATA_DIR / "sample_weather_forecast.csv"
SAMPLE_FEEDBACK = DATA_DIR / "sample_feedback.csv"
FEEDBACK_TRAINING = DATA_DIR / "feedback_training.csv"
SETTINGS_FILE = BASE_DIR / "settings.toml"
ASSETS_DIR = BASE_DIR / "assets"
RELEVANCE_TRAINING = DATA_DIR / "relevance_training.csv"

# "demo" (default, works offline) or "live" (tries the real connectors first,
# falls back to demo data per source when a connector fails).
DATA_MODE = os.getenv("AA_DATA_MODE", "demo").lower()
DASHBOARD_URL = os.getenv("AA_DASHBOARD_URL", "http://localhost:8501")

# --------------------------------------------------------------------------
# 8.1 Category weights (alpha_c). Must sum to 1.
# --------------------------------------------------------------------------
CATEGORIES = ["economic", "political", "social", "technological", "natural"]
CATEGORY_LABELS = {
    "economic": "Экономика",
    "political": "Политика и законы",
    "social": "Общество и кадры",
    "technological": "Техника и инфраструктура",
    "natural": "Природа и погода",
}
CATEGORY_WEIGHTS = {
    "economic": 0.30,
    "political": 0.20,
    "social": 0.15,
    "technological": 0.20,
    "natural": 0.15,
}

# --------------------------------------------------------------------------
# 8.3 Source reliability (Q_i) by source type.
# --------------------------------------------------------------------------
SOURCE_RELIABILITY = {
    "official": 1.00,          # official government / central bank
    "international_media": 0.85,
    "industry_high": 0.85,     # e.g. World Gold Council
    "industry": 0.75,
    "national_media": 0.75,    # established Kyrgyz news agencies
    "industry_low": 0.65,
    "unverified": 0.40,        # social media, Telegram channels
    "questionable": 0.20,      # anonymous forums
}

# Business significance (V_i)
SIGNIFICANCE_LEVELS = {
    "indirect": 0.2,
    "industry": 0.4,
    "one_department": 0.6,
    "several_departments": 0.8,
    "company_wide": 1.0,
}
# Novelty (U_i)
NOVELTY_LEVELS = {"new": 1.0, "update": 0.5, "repeat": 0.2}
DEDUP_REPEAT_SIMILARITY = 0.80   # cosine similarity => repeated information
DEDUP_UPDATE_SIMILARITY = 0.45   # cosine similarity => meaningful update of same event
DEDUP_WINDOW_DAYS = 5

# Temporal decay half-lives H (days) by event horizon
HALF_LIFE_DAYS = {
    "ordinary": 3.0,
    "weather": 1.5,
    "market": 5.0,
    "social": 7.0,
    "technology": 14.0,
    "regulatory": 30.0,
}
NEWS_LOOKBACK_DAYS = 45  # events older than this are excluded from the index

# Direct impact coefficient D_i by geographic / organisational proximity
DIRECT_IMPACT = {
    "company": 1.0,    # Alliance Altyn / Jeruy explicitly named
    "talas": 0.9,      # Talas Region
    "national": 0.75,  # Kyrgyzstan-wide
    "regional": 0.55,  # Central Asia / EAEU
    "global": 0.5,     # global market
    "industry": 0.4,   # generic industry information
}

# Relevance decision threshold for combined (rule + ML) relevance score
RELEVANCE_THRESHOLD = 0.5
RELEVANCE_RULE_WEIGHT = 0.6  # rule score weight; ML weight = 1 - this

# Direction classification: |polarity| below this => neutral / uncertain
DIRECTION_THRESHOLD = 0.75

# Department relevance threshold: M_ij below this is not treated as affected
DEPARTMENT_THRESHOLD = 0.25

# --------------------------------------------------------------------------
# 8.6 External indicators
# --------------------------------------------------------------------------
# direction: +1 higher is better, -1 higher is worse,
# "two_sided": deviation in either direction is adverse,
# "exposure": net direction from business exposure coefficients.
INDICATORS = {
    "gold_price": {
        "category": "economic", "label": "Цена золота", "unit": "$ за унцию", "direction": 1, "weight": 0.60,
        "seasonal": False, "baseline_days": 180, "topic": "gold",
        "departments": {"finance": 1.0, "management": 0.8, "processing": 0.3},
    },
    "usd_kgs": {
        "category": "economic", "label": "Курс доллара", "unit": "сом за $1", "direction": "exposure",
        "weight": 0.40, "seasonal": False, "baseline_days": 180, "topic": "fx",
        # Business exposure coefficients: positive => KGS depreciation helps.
        "exposure": {
            "usd_revenue": 0.60,          # gold sold in USD
            "local_costs_kgs": 0.30,      # salaries, local services cheaper in USD terms
            "imported_inputs_usd": -0.50, # equipment, reagents priced in USD
        },
        # Department-specific exposure (overrides the net value for that dept)
        "department_exposure": {"finance": 0.40, "procurement": -0.60, "hr": -0.30},
        "departments": {"finance": 1.0, "procurement": 0.7, "hr": 0.4, "management": 0.6},
    },
    "electricity_tariff": {
        "category": "economic", "label": "Тариф на электроэнергию (промышленность)", "unit": "сом за кВт·ч", "direction": -1,
        "weight": 0.40, "seasonal": False, "baseline_days": 365, "topic": "electricity",
        "departments": {"energy": 1.0, "processing": 0.7, "finance": 0.6, "mine": 0.4},
    },
    "diesel_price": {
        "category": "economic", "label": "Цена дизельного топлива", "unit": "сом за литр", "direction": -1, "weight": 0.30,
        "seasonal": False, "baseline_days": 180, "topic": "fuel",
        "departments": {"mine": 0.9, "procurement": 0.8, "finance": 0.5, "assets": 0.4},
    },
    "temperature": {
        "category": "natural", "label": "Температура воздуха у рудника (Талас)", "unit": "°C", "direction": "two_sided",
        "weight": 0.20, "seasonal": True, "baseline_days": 30, "topic": "weather",
        "departments": {"mine": 0.6, "camp": 0.7, "ohs": 0.6, "energy": 0.4},
    },
    "precipitation": {
        "category": "natural", "label": "Осадки за последние 7 дней", "unit": "мм", "direction": -1, "weight": 0.30,
        "seasonal": True, "baseline_days": 30, "topic": "weather",
        "departments": {"mine": 0.7, "geotech": 0.8, "procurement": 0.6, "ohs": 0.6, "ecology": 0.4},
    },
    "river_flow": {
        "category": "natural", "label": "Водность рек", "unit": "% от нормы", "direction": 1,
        "weight": 0.30, "seasonal": True, "baseline_days": 30, "topic": "water",
        "departments": {"energy": 1.0, "processing": 0.6, "ecology": 0.6},
    },
    "road_access": {
        "category": "technological", "label": "Проезд по дороге к руднику", "unit": "% дороги открыто", "direction": 1,
        "weight": 0.30, "seasonal": False, "baseline_days": 90, "topic": "roads",
        "departments": {"procurement": 1.0, "camp": 0.7, "mine": 0.6, "construction": 0.6},
    },
}
Z_CLIP = 4.0                    # winsorise standardized deviations (outliers)
MIN_HISTORY_POINTS = 20         # minimum history to compute a Z-score
SEASONAL_WINDOW_DAYS = 15       # +/- days around same calendar date of prior years

# Double-counting control: news linked to an indicator that is already in the
# index (same topic) keeps only this share of its weight.
OVERLAP_DISCOUNT = 0.5

# --------------------------------------------------------------------------
# 9. Reliability
# --------------------------------------------------------------------------
RELIABILITY_WEIGHTS = {"source": 0.5, "confirmation": 0.3, "completeness": 0.2}
LOW_RELIABILITY_WARNING = 0.55

# --------------------------------------------------------------------------
# 10. Forecasting
# --------------------------------------------------------------------------
EWMA_LAMBDA = 0.4
FORECAST_MIN_POINTS = 20       # below this: insufficient data
REGRESSION_MIN_POINTS = 40
TRAIN_SHARE = 0.7
HISTORY_DAYS = 90              # length of the computed daily index history (covers the 90-day filter)
FORECAST_HORIZON = 7

# --------------------------------------------------------------------------
# 13. Notifications
# --------------------------------------------------------------------------
CRITICAL_NEGATIVE_THRESHOLD = float(os.getenv("AA_CRITICAL_NEG", "-4.0"))
SIGNIFICANT_POSITIVE_THRESHOLD = float(os.getenv("AA_SIGNIFICANT_POS", "4.0"))
# Dashboard "high-impact" highlighting threshold. Because I_i averages five
# category scores, |I_i| >= 4 requires several categories at 4-5 at once; a
# lower attention threshold therefore highlights single-category serious events.
ATTENTION_THRESHOLD = float(os.getenv("AA_ATTENTION", "1.5"))
SMTP = {
    "host": os.getenv("SMTP_HOST", ""),
    "port": int(os.getenv("SMTP_PORT", "587")),
    "user": os.getenv("SMTP_USER", ""),
    "password": os.getenv("SMTP_PASSWORD", ""),
    "sender": os.getenv("SMTP_SENDER", "impact-intelligence@example.com"),
    "use_tls": os.getenv("SMTP_USE_TLS", "true").lower() == "true",
    "test_mode": os.getenv("EMAIL_TEST_MODE", "true").lower() == "true",
}
EXECUTIVE_RECIPIENTS = [r for r in os.getenv("AA_EXEC_RECIPIENTS", "").split(",") if r]

# --------------------------------------------------------------------------
# 7. Departments (configurable mapping dictionary)
# keywords: stems in EN/RU/KY with weight 0..1
# affinity: how much each risk category matters to the department (0..1)
# --------------------------------------------------------------------------
DEPARTMENTS = {
    "mine": {
        "name": "Рудник (открытые и подземные работы)",
        "description": "Добыча руды открытым и подземным способом на Джеруе.",
        "keywords": {"mining operation": 1.0, "open-pit": 1.0, "underground": 0.9, "blasting": 0.9,
                     "haul": 0.8, "explosive": 0.9, "diesel": 0.6, "fuel": 0.5, "road": 0.4,
                     "snow": 0.5, "avalanche": 0.8, "landslide": 0.8, "mudflow": 0.6, "earthquake": 0.7,
                     "рудник": 1.0, "карьер": 1.0, "горн": 0.7, "взрыв": 0.8, "топлив": 0.5,
                     "снег": 0.5, "лавин": 0.8, "сел": 0.4, "землетрясен": 0.7, "кен": 0.6},
        "affinity": {"economic": 0.3, "political": 0.2, "social": 0.2, "technological": 0.6, "natural": 0.9},
    },
    "processing": {
        "name": "Золотоизвлекательная фабрика",
        "description": "Переработка руды, реагенты, выщелачивание, извлечение золота.",
        "keywords": {"processing": 0.9, "cyanide": 1.0, "reagent": 1.0, "leach": 0.9, "recovery": 0.6,
                     "electricity": 0.5, "power outage": 0.7, "water": 0.4, "tailings": 0.7,
                     "цианид": 1.0, "реагент": 1.0, "переработ": 0.8, "фабрик": 0.8, "электроэнерг": 0.5,
                     "хвост": 0.6, "выщелач": 0.9},
        "affinity": {"economic": 0.4, "political": 0.2, "social": 0.1, "technological": 0.8, "natural": 0.4},
    },
    "energy": {
        "name": "Энергетика и ГЭС",
        "description": "Электроснабжение, гидроэнергетика, тарифы, надёжность сети.",
        "keywords": {"electricity": 1.0, "energy": 0.8, "tariff": 0.7, "hydropower": 1.0, "power": 0.6,
                     "grid": 0.8, "outage": 0.8, "blackout": 1.0, "toktogul": 0.9, "reservoir": 0.8,
                     "river": 0.6, "water level": 0.8, "drought": 0.7,
                     "электроэнерг": 1.0, "энерг": 0.8, "тариф": 0.7, "гэс": 1.0, "водохранилищ": 0.8,
                     "отключен": 0.8, "дефицит электро": 1.0, "электр": 0.8, "суу": 0.5},
        "affinity": {"economic": 0.5, "political": 0.3, "social": 0.1, "technological": 0.8, "natural": 0.7},
    },
    "assets": {
        "name": "Управление техническими активами",
        "description": "Обслуживание и надёжность горной и перерабатывающей техники.",
        "keywords": {"equipment": 1.0, "spare part": 1.0, "machinery": 0.9, "maintenance": 0.9,
                     "truck": 0.6, "excavator": 0.9, "import restriction": 0.7, "sanction": 0.5,
                     "оборудован": 1.0, "запчаст": 1.0, "техник": 0.7, "ремонт": 0.7, "санкц": 0.5},
        "affinity": {"economic": 0.5, "political": 0.3, "social": 0.0, "technological": 1.0, "natural": 0.2},
    },
    "geotech": {
        "name": "Геотехническая служба",
        "description": "Устойчивость бортов и склонов, сейсмика, грунтовые воды.",
        "keywords": {"earthquake": 1.0, "seismic": 1.0, "landslide": 1.0, "slope": 0.9, "mudflow": 0.9,
                     "rockfall": 0.9, "heavy rain": 0.6, "precipitation": 0.5, "ground": 0.4,
                     "землетрясен": 1.0, "сейсм": 1.0, "оползн": 1.0, "сел": 0.8, "склон": 0.9,
                     "жер титир": 1.0, "кар көчкү": 0.8},
        "affinity": {"economic": 0.0, "political": 0.0, "social": 0.0, "technological": 0.3, "natural": 1.0},
    },
    "construction": {
        "name": "Капитальное строительство",
        "description": "Капитальные проекты, стройматериалы, подрядчики, разрешения.",
        "keywords": {"construction": 1.0, "cement": 0.9, "steel": 0.7, "building permit": 0.9,
                     "contractor": 0.8, "infrastructure": 0.6, "road": 0.4, "snow": 0.3,
                     "строител": 1.0, "цемент": 0.9, "подрядчик": 0.8, "инфраструктур": 0.6},
        "affinity": {"economic": 0.5, "political": 0.3, "social": 0.1, "technological": 0.5, "natural": 0.5},
    },
    "procurement": {
        "name": "Закупки и логистика",
        "description": "Закупки, импорт, таможня, маршруты и сроки доставки.",
        "keywords": {"logistics": 1.0, "delivery": 0.9, "supply": 0.8, "import": 0.9, "customs": 1.0,
                     "border": 0.8, "road": 0.8, "pass": 0.6, "transport": 0.9, "freight": 0.9,
                     "rail": 0.7, "diesel": 0.6, "fuel": 0.6, "procure": 0.9, "sanction": 0.6,
                     "логист": 1.0, "постав": 0.9, "импорт": 0.9, "тамож": 1.0, "граница": 0.8,
                     "дорог": 0.8, "перевал": 0.9, "транспорт": 0.9, "груз": 0.9, "жол": 0.7},
        "affinity": {"economic": 0.7, "political": 0.5, "social": 0.1, "technological": 0.5, "natural": 0.6},
    },
    "finance": {
        "name": "Финансы и экономика",
        "description": "Выручка, затраты, налоги, валютные риски, бюджет.",
        "keywords": {"gold price": 1.0, "exchange rate": 1.0, "som": 0.6, "tax": 1.0, "royalty": 1.0,
                     "inflation": 0.9, "interest rate": 0.8, "budget": 0.5, "revenue": 0.8, "tariff": 0.5,
                     "цена на золото": 1.0, "курс": 1.0, "налог": 1.0, "роялти": 1.0, "инфляц": 0.9,
                     "ставк": 0.7, "сом": 0.6, "салык": 1.0, "алтындын баасы": 1.0},
        "affinity": {"economic": 1.0, "political": 0.5, "social": 0.1, "technological": 0.1, "natural": 0.1},
    },
    "hr": {
        "name": "Персонал (HR)",
        "description": "Подбор, зарплаты, рынок труда, миграция, трудовое право.",
        "keywords": {"labor": 1.0, "labour": 1.0, "salary": 1.0, "wage": 1.0, "employment": 0.9,
                     "migration": 0.9, "workforce": 0.9, "staff": 0.6, "training": 0.6, "union": 0.8,
                     "труд": 0.9, "зарплат": 1.0, "заработн": 1.0, "миграц": 0.9, "кадр": 0.9,
                     "занятост": 0.9, "эмгек": 0.9, "айлык": 1.0},
        "affinity": {"economic": 0.3, "political": 0.3, "social": 1.0, "technological": 0.1, "natural": 0.0},
    },
    "ohs": {
        "name": "Охрана труда и промбезопасность",
        "description": "Безопасность работ, правила промбезопасности, опасные условия.",
        "keywords": {"safety": 1.0, "accident": 1.0, "injury": 0.9, "hazard": 0.8, "inspection": 0.7,
                     "snow": 0.5, "avalanche": 0.9, "earthquake": 0.7, "extreme cold": 0.8, "heat": 0.5,
                     "explosive": 0.6, "безопасност": 1.0, "авари": 1.0, "травм": 0.9, "лавин": 0.9,
                     "мороз": 0.7, "коопсуздук": 1.0},
        "affinity": {"economic": 0.0, "political": 0.2, "social": 0.3, "technological": 0.6, "natural": 0.8},
    },
    "ecology": {
        "name": "Экология",
        "description": "Экологические требования, выбросы, водопользование, хвостохранилище.",
        "keywords": {"environment": 1.0, "ecolog": 1.0, "emission": 0.9, "pollution": 1.0, "water use": 0.9,
                     "tailings": 0.9, "cyanide": 0.8, "biodiversity": 0.8, "flood": 0.6, "drought": 0.6,
                     "climate": 0.6, "экологи": 1.0, "загрязн": 1.0, "выброс": 0.9, "природ": 0.8,
                     "водопольз": 0.9, "экология": 1.0, "жаратылыш": 0.8},
        "affinity": {"economic": 0.1, "political": 0.5, "social": 0.4, "technological": 0.2, "natural": 0.9},
    },
    "grpr": {
        "name": "GR и PR (госорганы и общество)",
        "description": "Отношения с властями, законы, местные сообщества, общественное мнение.",
        "keywords": {"government": 0.9, "cabinet": 0.9, "parliament": 0.9, "jogorku kenesh": 1.0,
                     "law": 0.8, "license": 0.9, "community": 1.0, "residents": 0.9, "protest": 1.0,
                     "public": 0.6, "village": 0.7, "social investment": 0.9, "regulation": 0.7,
                     "правительств": 0.9, "кабинет": 0.9, "жогорку кенеш": 1.0, "закон": 0.8,
                     "лиценз": 0.9, "жител": 0.9, "сообществ": 1.0, "митинг": 1.0, "протест": 1.0,
                     "айыл": 0.8, "тургундар": 0.9, "мыйзам": 0.8},
        "affinity": {"economic": 0.2, "political": 1.0, "social": 0.9, "technological": 0.0, "natural": 0.2},
    },
    "security": {
        "name": "Служба безопасности",
        "description": "Охрана объектов и грузов, протесты и беспорядки.",
        "keywords": {"security": 0.9, "theft": 1.0, "protest": 0.8, "unrest": 1.0, "blockade": 1.0,
                     "border": 0.5, "cyber": 0.5, "illegal mining": 1.0, "охран": 0.9, "краж": 1.0,
                     "блокад": 1.0, "беспоряд": 1.0, "незаконн": 0.8},
        "affinity": {"economic": 0.1, "political": 0.5, "social": 0.7, "technological": 0.4, "natural": 0.1},
    },
    "it": {
        "name": "ИТ и автоматизация",
        "description": "ИТ-системы, АСУ ТП/SCADA, связь, кибербезопасность.",
        "keywords": {"cyber": 1.0, "ransomware": 1.0, "scada": 1.0, "malware": 1.0, "hack": 0.9,
                     "internet": 0.7, "communication": 0.7, "automation": 0.9, "digital": 0.6,
                     "software": 0.7, "кибер": 1.0, "хакер": 0.9, "вирус-вымогател": 1.0,
                     "автоматизац": 0.9, "цифров": 0.6, "связ": 0.6},
        "affinity": {"economic": 0.1, "political": 0.1, "social": 0.0, "technological": 1.0, "natural": 0.0},
    },
    "analytics": {
        "name": "Аналитика, инновации и методология",
        "description": "Новые технологии, инновации, улучшение процессов на основе данных.",
        "keywords": {"technology": 0.8, "innovation": 1.0, "artificial intelligence": 0.9, "ai ": 0.6,
                     "automation": 0.7, "sensor": 0.7, "pilot": 0.5, "efficiency": 0.6, "digital": 0.6,
                     "инновац": 1.0, "технолог": 0.8, "искусственн": 0.9, "цифров": 0.6},
        "affinity": {"economic": 0.2, "political": 0.0, "social": 0.0, "technological": 0.8, "natural": 0.0},
    },
    "medical": {
        "name": "Медицинская служба",
        "description": "Здоровье работников, эпидемии, медпомощь.",
        "keywords": {"health": 0.9, "epidemic": 1.0, "influenza": 1.0, "disease": 0.9, "medical": 0.9,
                     "injury": 0.6, "extreme cold": 0.5, "heat": 0.4, "эпидеми": 1.0, "грипп": 1.0,
                     "здоровь": 0.9, "медицин": 0.9, "заболеван": 0.9},
        "affinity": {"economic": 0.0, "political": 0.0, "social": 0.5, "technological": 0.0, "natural": 0.4},
    },
    "camp": {
        "name": "Вахтовый посёлок и АХО",
        "description": "Вахтовый посёлок, питание, проживание, доставка людей на рудник.",
        "keywords": {"camp": 1.0, "food": 0.7, "accommodation": 0.8, "shift": 0.7, "bus": 0.6,
                     "road": 0.5, "snow": 0.6, "heating": 0.8, "extreme cold": 0.6, "water supply": 0.6,
                     "вахт": 0.9, "питани": 0.7, "отоплен": 0.8, "продукт": 0.6, "снег": 0.5},
        "affinity": {"economic": 0.3, "political": 0.0, "social": 0.4, "technological": 0.2, "natural": 0.7},
    },
    "legal": {
        "name": "Юридический отдел",
        "description": "Законы, лицензии, договоры, споры и соответствие требованиям.",
        "keywords": {"law ": 1.0, "законопроект": 1.0, "закон": 1.0, "мыйзам": 1.0, "licen": 1.0, "лиценз": 1.0,
                     "royalty": 0.8, "роялти": 0.8, "tax code": 0.9, "налогов": 0.8, "regulation": 0.8, "rules": 0.7,
                     "certification": 0.7, "permit": 0.7, "court": 1.0, "суд": 1.0, "contract": 0.7, "договор": 0.7,
                     "penalt": 0.8, "штраф": 0.8, "айып": 0.8, "talaptar": 0.7, "талаптар": 0.7, "third reading": 0.9,
                     "чтени": 0.9, "подписал": 0.8, "sanction": 0.6},
        "affinity": {"economic": 0.2, "political": 1.0, "social": 0.2, "technological": 0.1, "natural": 0.2},
    },
    "management": {
        "name": "Руководство компании",
        "description": "Общая стратегия и приоритеты внимания.",
        "keywords": {"alliance altyn": 1.0, "jeruy": 1.0, "джеруй": 1.0, "альянс алтын": 1.0,
                     "license": 0.8, "gold price": 0.7, "law": 0.5, "tax": 0.6, "лиценз": 0.8},
        "affinity": {"economic": 0.7, "political": 0.7, "social": 0.5, "technological": 0.4, "natural": 0.5},
    },
}
DEPARTMENT_ORDER = list(DEPARTMENTS.keys())

# --------------------------------------------------------------------------
# Visual identity (dashboard)
# --------------------------------------------------------------------------
# Цвета из брендбука «Альянс Алтын» (раздел III «Цветовая палитра»)
COLORS = {
    "yellow": "#FCB018",      # основной цвет бренда
    "orange": "#FF760D",      # акцентный цвет бренда
    "charcoal": "#333333",    # тёмно-серый
    "charcoal_2": "#646464",  # серый
    "light_grey": "#A7A7A7",  # светло-серый
    "black": "#000000",
    "bg": "#F7F7F5",
    "card": "#FFFFFF",
    "text": "#1A1A1A",
    "muted": "#646464",
    "grid": "#E8E8E6",
    # смысловые цвета по ТЗ: красный — угроза, серый — нейтрально, синий — возможность
    "negative": "#E22D00",    # «Авария» из брендбука
    "positive": "#3B73C4",    # синий из природного градиента бренда
    "neutral": "#A7A7A7",
    "norm": "#00948D",        # «Норма» из брендбука
}
# Цвета пяти направлений (проверены на различимость при нарушениях цветового зрения)
CATEGORY_COLORS = {
    "economic": "#E86A0C",
    "political": "#8A5CC8",
    "social": "#C2558A",
    "technological": "#B8860B",
    "natural": "#00948D",
}


# --------------------------------------------------------------------------
# Delivery, schedule, pilot departments, social and nature settings
# --------------------------------------------------------------------------
TELEGRAM = {
    "token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
    "chat_ids": [c for c in os.getenv("TELEGRAM_CHAT_IDS", "").split(",") if c],
    "test_mode": os.getenv("TELEGRAM_TEST_MODE", "true").lower() == "true",
}
SCHEDULE = {"collect": "07:00", "digest": "08:00", "alerts_every_min": 30}
PILOT_DEPARTMENTS = ["finance", "procurement", "grpr", "mine", "legal"]
SOCIAL = {"baseline_days": 28, "band_sigma": 2.0}
NATURE = {"snow_cm": 20.0, "precip_mm": 25.0, "frost_c": -30.0, "road_open_pct": 60.0}
JERUY_COORDS = (42.52, 72.24)
USEFUL_THRESHOLD = 3   # оценка 3+ из 5 = «полезно»

_SETTINGS_KEYS = {
    "экономика": "economic", "политика": "political", "социум": "social", "технологии": "technological",
    "природа": "natural",
}


def apply_settings(path=None) -> dict:
    """Read settings.toml (editable without a programmer) and override defaults."""
    import tomllib

    global CATEGORY_WEIGHTS, CRITICAL_NEGATIVE_THRESHOLD, SIGNIFICANT_POSITIVE_THRESHOLD, ATTENTION_THRESHOLD
    global LOW_RELIABILITY_WARNING, EWMA_LAMBDA, FORECAST_HORIZON, PILOT_DEPARTMENTS
    p = Path(path or SETTINGS_FILE)
    if not p.exists():
        return {}
    with p.open("rb") as fh:
        s = tomllib.load(fh)
    w = s.get("веса_направлений", {})
    if w:
        raw = {_SETTINGS_KEYS[k]: float(v) for k, v in w.items() if k in _SETTINGS_KEYS}
        total = sum(raw.values())
        if total > 0 and set(raw) == set(CATEGORIES):
            CATEGORY_WEIGHTS = {c: raw[c] / total for c in CATEGORIES}
    t = s.get("пороги", {})
    CRITICAL_NEGATIVE_THRESHOLD = float(t.get("критично_негатив", CRITICAL_NEGATIVE_THRESHOLD))
    SIGNIFICANT_POSITIVE_THRESHOLD = float(t.get("значимо_позитив", SIGNIFICANT_POSITIVE_THRESHOLD))
    ATTENTION_THRESHOLD = float(t.get("важное_событие", ATTENTION_THRESHOLD))
    LOW_RELIABILITY_WARNING = float(t.get("низкая_достоверность", LOW_RELIABILITY_WARNING))
    hl = s.get("устаревание_дней", {})
    for ru, key in {"погода": "weather", "обычная": "ordinary", "рынок": "market", "общество": "social",
                    "технологии": "technology", "законы": "regulatory"}.items():
        if ru in hl:
            HALF_LIFE_DAYS[key] = float(hl[ru])
    q = s.get("надёжность_источников", {})
    for ru, keys in {"официальный": ["official"], "международные_сми": ["international_media", "industry_high"],
                     "национальные_сми": ["national_media"], "отраслевое_издание": ["industry"],
                     "непроверенный": ["unverified"], "сомнительный": ["questionable"]}.items():
        if ru in q:
            for k in keys:
                SOURCE_RELIABILITY[k] = float(q[ru])
    f = s.get("прогноз", {})
    EWMA_LAMBDA = float(f.get("лямбда", EWMA_LAMBDA))
    FORECAST_HORIZON = int(f.get("горизонт_дней", FORECAST_HORIZON))
    r = s.get("расписание", {})
    SCHEDULE.update({"collect": r.get("сбор_данных", SCHEDULE["collect"]),
                     "digest": r.get("дайджест", SCHEDULE["digest"]),
                     "alerts_every_min": int(r.get("проверка_срочных_минут", SCHEDULE["alerts_every_min"]))})
    pd_ = s.get("пилотные_отделы", {}).get("список")
    if pd_:
        PILOT_DEPARTMENTS = [d for d in pd_ if d in DEPARTMENTS]
    so = s.get("социум", {})
    SOCIAL.update({"baseline_days": int(so.get("окно_нормы_дней", SOCIAL["baseline_days"])),
                   "band_sigma": float(so.get("ширина_коридора", SOCIAL["band_sigma"]))})
    na = s.get("природа", {})
    NATURE.update({"snow_cm": float(na.get("снег_см_в_день", NATURE["snow_cm"])),
                   "precip_mm": float(na.get("осадки_мм_в_день", NATURE["precip_mm"])),
                   "frost_c": float(na.get("мороз_ниже_C", NATURE["frost_c"])),
                   "road_open_pct": float(na.get("дорога_открыта_меньше_проц", NATURE["road_open_pct"]))})
    return s


def model_parameters() -> dict:
    """Snapshot of every parameter that influences the analysis (stored per run)."""
    return {
        "model_version": MODEL_VERSION,
        "category_weights": CATEGORY_WEIGHTS,
        "source_reliability": SOURCE_RELIABILITY,
        "significance_levels": SIGNIFICANCE_LEVELS,
        "novelty_levels": NOVELTY_LEVELS,
        "half_life_days": HALF_LIFE_DAYS,
        "direct_impact": DIRECT_IMPACT,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "direction_threshold": DIRECTION_THRESHOLD,
        "department_threshold": DEPARTMENT_THRESHOLD,
        "overlap_discount": OVERLAP_DISCOUNT,
        "reliability_weights": RELIABILITY_WEIGHTS,
        "ewma_lambda": EWMA_LAMBDA,
        "indicator_weights": {k: v["weight"] for k, v in INDICATORS.items()},
    }


apply_settings()
