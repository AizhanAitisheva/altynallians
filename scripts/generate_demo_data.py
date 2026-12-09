"""Generate the DEMONSTRATION dataset (deterministic, seed-based).

Everything produced here is SIMULATED. News texts are invented scenarios
attributed to generic placeholder sources ("DEMO · ..."), never to real
outlets, and every URL uses the reserved .invalid domain. Indicator series
are synthetic random walks / seasonal curves shaped to be plausible for a
demo; they are NOT real market or weather observations.

label_relevant / label_direction are expert annotations used ONLY to
validate the NLP pipeline (model_validation_results); the scoring engine
never reads them.

Run:  python -m scripts.generate_demo_data
"""
from __future__ import annotations

import csv
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

END_DATE = date(2026, 12, 8)

# (date, source, title, text, label_relevant, label_direction)
NEWS = [
    ("2026-10-20", "demo_national", "Kyrgyz statistics committee publishes monthly industrial output report",
     "The National Statistical Committee published its monthly report. Mining and quarrying output in Kyrgyzstan was unchanged compared with the previous month; gold production volumes were stable.", 1, 0),
    ("2026-10-20", "demo_wire", "Gold climbs to record as central banks extend purchases",
     "Spot gold prices rose 2.1% to a record high as central banks continued buying bullion and the US dollar weakened. Analysts expect gold prices to remain supported through the end of the year.", 1, 1),
    ("2026-10-21", "demo_national", "Gold price hits new record high as central banks extend purchases",
     "The gold price rose to a record high as central banks continued buying bullion and the dollar weakened, analysts said. Gold prices are expected to remain supported.", 1, 1),
    ("2026-10-22", "demo_official", "Кабинет министров одобрил законопроект о повышении ставки роялти на золото",
     "Кабинет министров Кыргызской Республики одобрил законопроект о повышении ставки налога роялти для недропользователей, добывающих золото, с 1 января. Документ направлен в Жогорку Кенеш для рассмотрения.", 1, -1),
    ("2026-10-23", "demo_national", "Жогорку Кенеш рассмотрит повышение ставки роялти на золото в первом чтении",
     "Депутаты Жогорку Кенеша рассмотрят в первом чтении законопроект о повышении ставки роялти для золотодобывающих компаний. Отраслевые ассоциации заявили, что повышение налога увеличит нагрузку на недропользователей.", 1, -1),
    ("2026-10-24", "demo_wire", "Kyrgyzstan national football team wins friendly match against Oman",
     "The national football team won a friendly match 2-1 in Bishkek. The coach praised the young squad ahead of the qualifying campaign.", 0, 0),
    ("2026-10-25", "demo_industry", "New AI-based ore sorting technology cuts processing energy use by 15%",
     "A pilot of sensor-based ore sorting using artificial intelligence reduced energy consumption at a gold processing plant by 15% and improved recovery. Vendors plan to offer the technology to mines in Central Asia.", 1, 1),
    ("2026-10-26", "demo_national", "Talas regional administration and mining companies sign social partnership memorandum",
     "The Talas regional administration and gold mining companies signed a memorandum on social investment, local employment and support for village infrastructure. Residents welcomed the agreement.", 1, 1),
    ("2026-10-27", "demo_central_bank", "National Bank keeps policy rate unchanged at 9%; som stable against the dollar",
     "The National Bank of the Kyrgyz Republic kept the policy rate unchanged at 9%. The exchange rate of the som against the US dollar remained stable and inflation was in line with the forecast.", 1, 0),
    ("2026-10-28", "demo_telegram", "В Телеграм-канале сообщают о возможной блокаде дороги к руднику жителями села Таласского района",
     "Анонимный Телеграм-канал утверждает, что жители одного из сел Таласского района могут перекрыть дорогу к руднику, требуя трудоустройства. Официального подтверждения нет.", 1, -1),
    ("2026-10-29", "demo_national", "Жители села в Таласской области договорились с золотодобывающей компанией о программе трудоустройства",
     "На встрече жителей села с представителями золотодобывающей компании достигнута договоренность о программе трудоустройства местных жителей и ремонте дороги. Стороны отметили конструктивный диалог.", 1, 1),
    ("2026-10-30", "demo_wire", "Hollywood actor opens new restaurant in Los Angeles",
     "The actor said the restaurant will serve seasonal Californian cuisine. Reservations are already booked for two months.", 0, 0),
    ("2026-10-31", "demo_national", "Average salaries in Kyrgyz mining sector up 18% year on year",
     "Average wages in the mining sector rose 18% year on year as companies compete for qualified workers. The labor market for engineers and mechanics remains tight, increasing salary costs for employers.", 1, -1),
    ("2026-11-01", "demo_official", "Ministry of Energy announces planned power outages for grid maintenance in Talas Region",
     "The Ministry of Energy announced planned electricity outages for maintenance of the grid in Talas Region on November 10-12. Industrial consumers are advised to prepare backup power.", 1, -1),
    ("2026-11-02", "demo_industry", "Mining equipment makers report longer delivery times for excavator spare parts",
     "Global manufacturers of mining equipment report delivery times for excavator and haul truck spare parts have increased to 9-12 months because of component shortages.", 1, -1),
    ("2026-11-03", "demo_official", "Government restricts import of certain industrial explosives pending new certification rules",
     "The Cabinet of Ministers introduced a temporary restriction on the import of certain industrial explosives until new certification rules are adopted. Mining companies must obtain additional permits.", 1, -1),
    ("2026-11-04", "demo_national", "Талас облусунда катуу кар жаап, тоо жолдорунда убактылуу чектөөлөр киргизилди",
     "Талас облусунда катуу кар жаады. Тоо жолдорунда жана Өтмөк ашуусунда оор жүк ташуучу унаалар үчүн убактылуу чектөөлөр киргизилди.", 1, -1),
    ("2026-11-04", "demo_national_b", "Сильный снегопад: на перевале Отмок введены временные ограничения движения",
     "Из-за сильного снегопада на перевале Отмок введены временные ограничения движения для грузового транспорта. Дорожные службы ведут расчистку трассы Бишкек – Талас.", 1, -1),
    ("2026-11-04", "demo_wire", "Heavy snowfall causes temporary restrictions on mountain roads in Talas Region",
     "Heavy snowfall caused temporary restrictions on mountain roads in Talas Region, including the Otmok pass. Freight transport was halted while road services cleared snow.", 1, -1),
    ("2026-11-05", "demo_official", "МЧС: угроза схода лавин на автодорогах Таласской области сохраняется",
     "Министерство чрезвычайных ситуаций предупреждает о сохраняющейся угрозе схода лавин на горных участках автодорог Таласской области. Рекомендуется ограничить поездки.", 1, -1),
    ("2026-11-05", "demo_industry", "Drought outlook: reduced river flow expected next summer in northern Kyrgyzstan",
     "Hydrologists forecast below-normal snowpack and reduced river flow next summer in northern Kyrgyzstan, which may limit water availability for hydropower and industry.", 1, -1),
    ("2026-11-06", "demo_national", "Road through Otmok pass reopened after snow clearing",
     "Road services reopened the Otmok pass for all vehicles after clearing snow. Freight transport to Talas Region has resumed.", 1, 1),
    ("2026-11-07", "demo_wire", "Kyrgyz boxer wins gold medal at Asian championship",
     "The boxer won the gold medal in the 69 kg category at the Asian championship. It is the country's third gold medal at the tournament.", 0, 0),
    ("2026-11-08", "demo_central_bank", "Национальный банк: официальный курс доллара к сому вырос до 89,4 сома",
     "Официальный курс доллара США к сому вырос до 89,4 сома. Национальный банк провел интервенции на валютном рынке.", 1, 0),
    ("2026-11-09", "demo_industry", "Cyanide reagent supplier raises prices by 12% for Central Asian customers",
     "A major supplier of sodium cyanide and processing reagents raised prices by 12% for customers in Central Asia, citing higher transport and energy costs.", 1, -1),
    ("2026-11-10", "demo_wire", "Ransomware attack disrupts processing plant of a Central Asian copper miner",
     "A ransomware attack disrupted IT systems and SCADA at the processing plant of a Central Asian copper mining company, halting production for three days.", 1, -1),
    ("2026-11-11", "demo_official", "Ministry of Natural Resources publishes draft rules tightening tailings facility inspections",
     "The Ministry of Natural Resources, Ecology and Technical Supervision published draft environmental rules that tighten inspections of tailings storage facilities and increase penalties for pollution.", 1, -1),
    ("2026-11-12", "demo_national", "Labour migration outflow rises; mining firms report shortage of qualified mechanics",
     "Labour migration from Kyrgyzstan increased this autumn. Mining companies report a shortage of qualified mechanics and drivers and difficulties with recruitment.", 1, -1),
    ("2026-11-12", "demo_industry", "Remote-controlled underground drilling rigs reduce accident rates, study finds",
     "An industry study found that remote-controlled underground drilling rigs and automation reduced accident and injury rates at gold mines while improving productivity.", 1, 1),
    ("2026-11-13", "demo_forum", "На форуме пишут, что лицензию на месторождение Джеруй могут отозвать",
     "Анонимный пользователь форума утверждает, что лицензию на разработку месторождения Джеруй могут отозвать.", 1, -1),
    ("2026-11-14", "demo_official", "Министерство природных ресурсов опровергло слухи об отзыве лицензий у золотодобывающих компаний",
     "Министерство природных ресурсов официально опровергло слухи об отзыве лицензий у золотодобывающих компаний. Все действующие лицензии сохраняются, лицензионные условия выполняются.", 1, 1),
    ("2026-11-15", "demo_wire", "Celebrity couple announces engagement at Paris fashion week",
     "The couple announced their engagement during a show at Paris fashion week, delighting fans.", 0, 0),
    ("2026-11-16", "demo_industry", "Battery-electric haul trucks successfully tested at high-altitude gold mine",
     "Battery-electric haul trucks were successfully tested at a high-altitude open-pit gold mine, cutting diesel fuel use and maintenance costs.", 1, 1),
    ("2026-11-17", "demo_national", "Toktogul reservoir below average; energy ministry warns of winter electricity deficit",
     "The water level in the Toktogul reservoir is below the long-term average. The energy ministry warned of a possible electricity deficit this winter and may introduce consumption limits.", 1, -1),
    ("2026-11-18", "demo_official", "Cabinet approves increase of industrial electricity tariffs by 20% from January",
     "The Cabinet of Ministers approved an increase of electricity tariffs for industrial consumers, including mining companies, by 20% from January 1.", 1, -1),
    ("2026-11-19", "demo_national_b", "Тарифы на электроэнергию для промышленных предприятий повысят на 20% с января",
     "Правительство утвердило повышение тарифов на электроэнергию для промышленных предприятий, в том числе горнодобывающих, на 20% с 1 января.", 1, -1),
    ("2026-11-20", "demo_wire", "Gold extends rally as inflation data boosts safe-haven demand",
     "Gold prices extended their rally as inflation data boosted safe-haven demand. Gold rose 1.6% on the day.", 1, 1),
    ("2026-11-21", "demo_national", "New shopping mall opens in Bishkek with 120 stores",
     "A new shopping mall with 120 stores, a cinema and a food court opened in Bishkek.", 0, 0),
    ("2026-11-22", "demo_official", "Kyrgyzstan and Kazakhstan agree to simplify customs procedures for industrial cargo",
     "Kyrgyzstan and Kazakhstan agreed to simplify customs procedures and border crossing for industrial cargo, which is expected to shorten delivery times for imported equipment.", 1, 1),
    ("2026-11-23", "demo_industry", "Gold demand report: investment demand rises while mine supply stays flat",
     "A quarterly gold demand report shows investment demand for gold rising while mine supply stayed flat, supporting gold prices.", 1, 1),
    ("2026-11-24", "demo_national", "Diesel fuel prices rise for third week amid supply constraints",
     "Diesel fuel prices in Kyrgyzstan rose for the third consecutive week because of supply constraints on imports from Russia.", 1, -1),
    ("2026-11-25", "demo_official", "Earthquake of magnitude 4.6 recorded in Talas Region; no damage reported",
     "Seismologists recorded an earthquake of magnitude 4.6 in Talas Region. No damage or casualties were reported.", 1, 0),
    ("2026-11-26", "demo_national", "Government launches vocational training program for mining specialists in Talas",
     "The government launched a vocational training program for mining specialists in Talas Region to reduce the shortage of qualified workers.", 1, 1),
    ("2026-11-27", "demo_wire", "Tech giant unveils new smartphone with foldable display",
     "The company unveiled a new smartphone with a foldable display and improved camera.", 0, 0),
    ("2026-11-27", "demo_official", "State inspection completes industrial safety audit of Talas mining enterprises without major findings",
     "The state technical supervision inspectorate completed a routine industrial safety audit of mining enterprises in Talas Region without major findings.", 1, 1),
    ("2026-11-28", "demo_official", "Parliament adopts law raising royalty rate for gold mining companies in third reading",
     "The Jogorku Kenesh adopted in the third reading the law raising the royalty tax rate for gold mining companies from January 1. The law now goes to the President for signature.", 1, -1),
    ("2026-11-29", "demo_national", "Президент подписал закон о повышении ставки роялти для золотодобывающих компаний",
     "Президент подписал закон о повышении ставки роялти для золотодобывающих компаний. Закон вступает в силу с 1 января.", 1, -1),
    ("2026-11-30", "demo_wire", "Gold price slips from record as dollar strengthens",
     "The gold price fell 1.8% from its record as the US dollar strengthened after strong economic data.", 1, -1),
    ("2026-12-01", "demo_industry", "Sanctions on suppliers delay deliveries of mining equipment to Central Asia",
     "New sanctions on several equipment suppliers have delayed deliveries of mining equipment and spare parts to Central Asia by up to six months.", 1, -1),
    ("2026-12-02", "demo_national", "Talas residents hold peaceful protest demanding more local jobs at gold mine",
     "Residents of a Talas district village held a peaceful protest demanding more local jobs at a gold mine and road repairs.", 1, -1),
    ("2026-12-02", "demo_wire", "Film festival in Bishkek awards best documentary",
     "The festival jury awarded the prize for best documentary to a film about nomadic traditions.", 0, 0),
    ("2026-12-03", "demo_official", "Jeruy deposit operator and Talas district authorities agree on local hiring and road repair program",
     "The operator of the Jeruy gold deposit and Talas district authorities agreed on a local hiring program and repair of the village road. Community representatives welcomed the agreement.", 1, 1),
    ("2026-12-03", "demo_wire", "European football league announces new broadcasting deal",
     "The league signed a new five-year broadcasting deal.", 0, 0),
    ("2026-12-04", "demo_official", "Weather service warns of heavy snowfall and extreme cold in Talas Region from December 6",
     "The weather service issued a warning: heavy snowfall and extreme cold down to minus 25 degrees are expected in Talas Region from December 6. Possible restrictions on mountain roads.", 1, -1),
    ("2026-12-04", "demo_telegram", "Говорят, что трасса Бишкек–Талас уже закрыта из-за снега",
     "В Телеграм-канале пишут, что трасса Бишкек – Талас уже закрыта из-за снега. Официального подтверждения нет.", 1, -1),
    ("2026-12-05", "demo_central_bank", "National Bank raises policy rate to 10% to curb inflation",
     "The National Bank raised the policy rate to 10% to curb inflation, increasing the cost of borrowing.", 1, -1),
    ("2026-12-05", "demo_industry", "Cybersecurity agency warns industrial companies of phishing campaign targeting SCADA engineers",
     "A cybersecurity agency warned industrial and mining companies of a phishing campaign targeting SCADA and automation engineers with malware.", 1, -1),
    ("2026-12-06", "demo_wire", "Gold rebounds to near record as central bank buying resumes",
     "Gold rebounded to near its record high as central bank buying resumed. Gold prices rose 1.9%.", 1, 1),
    ("2026-12-06", "demo_national", "Experts assess low mudflow risk for Talas valleys this winter",
     "Experts assessed the mudflow and landslide risk for Talas valleys this winter as low thanks to stable slopes.", 1, 1),
    ("2026-12-07", "demo_official", "Правительство утвердило программу модернизации электросетей Таласской области",
     "Правительство утвердило программу модернизации электросетей Таласской области, которая повысит надежность электроснабжения промышленных предприятий.", 1, 1),
    ("2026-12-07", "demo_national", "Restaurant chain launches winter menu across Bishkek",
     "The restaurant chain launched a winter menu with new soups and desserts.", 0, 0),
    ("2026-12-08", "demo_official", "Mountain roads in Talas Region temporarily closed for heavy vehicles due to snowfall",
     "Mountain roads in Talas Region, including the Otmok pass, were temporarily closed for heavy vehicles due to heavy snowfall. Road services are clearing snow.", 1, -1),
    ("2026-12-08", "demo_wire", "Gold mining stocks rise as gold price nears record",
     "Shares of gold mining companies rose as the gold price approached its record high.", 1, 1),
    ("2026-12-08", "demo_national", "Өкмөт тоо-кен тармагына жаңы экологиялык талаптарды киргизүүнү сунуштады",
     "Өкмөт тоо-кен компаниялары үчүн жаңы экологиялык талаптарды жана айлана-чөйрөнү булгагандыгы үчүн айыптарды көбөйтүүнү сунуштады.", 1, -1),
]


def write_news(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["news_id", "published_at", "source_id", "title", "text", "url",
                    "data_status", "label_relevant", "label_direction"])
        for i, (d, src, title, text, rel, direction) in enumerate(NEWS, start=1):
            nid = f"DEMO-{i:03d}"
            w.writerow([nid, d, src, title, text, f"https://demo.alliance-altyn.invalid/news/{nid}",
                        "demo", rel, direction])


def _series(rng: np.random.Generator, days: list[date]) -> dict[str, np.ndarray]:
    n = len(days)
    t = np.arange(n)
    doy = np.array([d.timetuple().tm_yday for d in days])
    idx = {d: i for i, d in enumerate(days)}

    def at(ds: str) -> int:
        return idx[date.fromisoformat(ds)]

    # Gold: drift + noise + scripted moves that match the demo news storyline
    ret = rng.normal(0.0007, 0.008, n)
    for ds, bump in [("2026-10-20", 0.021), ("2026-11-20", 0.016), ("2026-11-30", -0.018),
                     ("2026-12-06", 0.019), ("2026-12-08", 0.006)]:
        ret[at(ds)] = bump
    gold = 2650 * np.exp(np.cumsum(ret))

    usd = 87.4 + np.cumsum(rng.normal(0, 0.03, n))
    usd = np.clip(usd, 86.8, 88.2)
    usd[at("2026-11-08"):] += np.linspace(1.2, 1.4, n - at("2026-11-08"))

    tariff = np.where(t < at("2025-05-01"), 1.98, 2.24)

    diesel = 72 + np.cumsum(rng.normal(0.01, 0.12, n))
    diesel[at("2026-11-10"):] += np.linspace(0, 6, n - at("2026-11-10"))

    temp = -2 + 12 * np.sin(2 * math.pi * (doy - 110) / 365.25) + rng.normal(0, 2.5, n)
    temp[at("2026-12-06"):] -= np.array([9, 13, 15])[: n - at("2026-12-06")]

    daily_p = np.clip(rng.gamma(0.6, 2.2, n) * (1 + 0.5 * np.sin(2 * math.pi * (doy - 60) / 365.25)), 0, None)
    for ds, amt in [("2026-11-03", 18), ("2026-11-04", 26), ("2026-12-06", 22), ("2026-12-07", 15), ("2026-12-08", 12)]:
        daily_p[at(ds)] += amt
    precip7 = np.convolve(daily_p, np.ones(7), mode="full")[:n]

    river = 100 + 6 * np.sin(2 * math.pi * (doy - 150) / 365.25) + rng.normal(0, 4, n)
    river[at("2026-06-01"):] -= np.linspace(0, 18, n - at("2026-06-01"))

    road = np.full(n, 100.0)
    for ds, v in [("2026-11-04", 55), ("2026-11-05", 70), ("2026-12-04", 95), ("2026-12-06", 80),
                  ("2026-12-07", 70), ("2026-12-08", 60), ("2025-12-20", 70), ("2026-01-15", 75)]:
        road[at(ds)] = v
    return {"gold_price": gold, "usd_kgs": usd, "electricity_tariff": tariff, "diesel_price": diesel,
            "temperature": temp, "precipitation": precip7, "river_flow": river, "road_access": road}


def write_indicators(path: Path) -> None:
    rng = np.random.default_rng(20261208)
    days = [END_DATE - timedelta(days=i) for i in range(729, -1, -1)]
    series = _series(rng, days)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["indicator_id", "obs_date", "value", "unit", "source", "data_status"])
        for key, values in series.items():
            unit = config.INDICATORS[key]["unit"]
            for d, v in zip(days, values):
                w.writerow([key, d.isoformat(), round(float(v), 3), unit, "DEMO · synthetic series", "demo"])


# ---------------------------------------------------------------- social media
# Шаблоны демо-постов из публичных аккаунтов Таласа (вымышленные).
SOCIAL_TEMPLATES = {
    "трудоустройство": [
        ("Требуем, чтобы рудник брал на работу местных, а не приезжих", -1),
        ("Опять не взяли наших ребят на рудник, жители недовольны", -1),
        ("Рудник Джеруй объявил набор водителей, спасибо что берут местных", 1),
        ("Кен ишканасы жергиликтүү жаштарды жумушка алды, рахмат", 1),
        ("Кто знает, есть вакансии на Джеруе? Подскажите", 0),
    ],
    "дороги": [
        ("Дорогу к селу разбили большегрузы рудника, когда отремонтируют?", -1),
        ("Компания отремонтировала дорогу в селе, спасибо", 1),
        ("Жол оңдолду, компанияга ыраазычылык", 1),
        ("По трассе на Талас снова пробки из-за грузовиков с рудника", -1),
        ("Сегодня видели колонну техники на Джеруй", 0),
    ],
    "экология": [
        ("Жители переживают за воду в реке ниже рудника, просим проверить", -1),
        ("Говорят, что рудник загрязняет пастбища, это правда?", -1),
        ("Экологи провели замеры воды возле Джеруя, нарушений нет", 1),
        ("Компания провела субботник и посадила деревья в райцентре", 1),
    ],
    "социальные проекты": [
        ("Рудник построил спортзал для школы, дети рады, спасибо", 1),
        ("Альянс Алтын помог больнице с оборудованием", 1),
        ("Мектепке жаңы спорт зал курулду, рахмат", 1),
        ("Обещали построить детсад, но пока ничего не сделали", -1),
    ],
    "зарплаты и условия": [
        ("Работники рудника жалуются на задержку вахтового автобуса", -1),
        ("На Джеруе подняли зарплату водителям, хорошая новость", 1),
        ("Сколько платят на руднике сейчас? Интересуюсь", 0),
    ],
    "протесты": [
        ("Жители собираются выйти на митинг у дороги к руднику, требуют работу", -1),
        ("Протест у въезда на рудник, перекрыли дорогу на час", -1),
        ("Айыл тургундары митингге чыгышты, жумуш талап кылышат", -1),
    ],
}
PLATFORMS = ["ДЕМО · Telegram-канал новостей Таласа", "ДЕМО · Facebook-группа жителей района",
             "ДЕМО · Instagram-страница «Талас сегодня»", "ДЕМО · Telegram-чат жителей сёл"]


def write_social(path: Path) -> None:
    rng = np.random.default_rng(777)
    days = [END_DATE - timedelta(days=i) for i in range(89, -1, -1)]
    spikes = {date(2026, 10, 28): ("протесты", 9), date(2026, 10, 29): ("трудоустройство", 5),
              date(2026, 12, 1): ("протесты", 8), date(2026, 12, 2): ("протесты", 16),
              date(2026, 12, 3): ("трудоустройство", 9), date(2026, 11, 5): ("дороги", 6),
              date(2026, 12, 8): ("дороги", 5)}
    topics = [t for t in SOCIAL_TEMPLATES if t != "протесты"]
    rows, n = [], 0
    for d in days:
        base = int(rng.poisson(5))
        picks = [topics[i] for i in rng.integers(0, len(topics), base)]
        if d in spikes:
            t, extra = spikes[d]
            picks += [t] * extra
        for topic in picks:
            tpls = SOCIAL_TEMPLATES[topic]
            text, _ = tpls[int(rng.integers(0, len(tpls)))]
            if topic == "трудоустройство" and d == date(2026, 12, 3):
                text = tpls[2][0] if rng.random() < 0.6 else tpls[3][0]
            n += 1
            rows.append([f"SOC-{n:04d}", d.isoformat(), PLATFORMS[int(rng.integers(0, len(PLATFORMS)))], text,
                         f"https://demo.alliance-altyn.invalid/social/SOC-{n:04d}", "demo"])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["post_id", "published_at", "platform", "text", "url", "data_status"])
        w.writerows(rows)


def write_forecast(path: Path) -> None:
    """Демо-прогноз погоды у Джеруя на 7 дней после последней даты данных."""
    rows = [  # date offset, t_max, t_min, precip mm, snow cm, wind m/s
        (1, -14, -27, 14, 22, 9), (2, -12, -25, 9, 14, 7), (3, -9, -20, 2, 3, 5),
        (4, -6, -16, 0, 0, 4), (5, -4, -14, 0, 0, 3), (6, -7, -18, 6, 9, 8), (7, -10, -22, 11, 17, 11),
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["forecast_date", "t_max", "t_min", "precip_mm", "snow_cm", "wind_ms", "source", "data_status"])
        for off, tx, tn, p, sn, wd in rows:
            w.writerow([(END_DATE + timedelta(days=off)).isoformat(), tx, tn, p, sn, wd,
                        "ДЕМО · модельный прогноз (вымышленный)", "demo"])


if __name__ == "__main__":
    write_news(config.SAMPLE_NEWS)
    write_indicators(config.SAMPLE_INDICATORS)
    write_social(config.SAMPLE_SOCIAL)
    write_forecast(config.SAMPLE_FORECAST)
    print(f"Wrote {len(NEWS)} demo news items and indicator history to {config.DATA_DIR}")
