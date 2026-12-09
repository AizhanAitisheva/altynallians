"""Business-consequence and recommended-action rules.

Recommendations are derived from the event content and the available
evidence only. Wording is adapted to the reliability and type of the event:
a warning is never described as a disruption that has happened, and an
unverified report is flagged for verification instead of action.
The system gives analytical support; decisions remain with the responsible
specialists.
"""
from __future__ import annotations

import re

import config
from processing.cleaner import normalize_for_matching

# (pattern, business impact, recommended action, departments)
RULES: list[tuple[str, str, str, list[str]]] = [
    (r"(опроверг|denied)", "Официальный источник опроверг слухи — с лицензией всё в порядке.",
     "GR: держать в курсе. Других действий не требуется — только наблюдать.", ["grpr", "management"]),
    (r"(отозвать|revoke)", "Слух о возможном отзыве лицензии — был бы критичен для компании, если подтвердится.",
     "Проверить через официальные каналы (министерство, реестр лицензий). Не считать фактом.",
     ["grpr", "management"]),
    (r"(royalt|роялти|налог|tax rate|салык)", "Налоговая нагрузка на продажу золота вырастет с даты вступления в силу.",
     "Финансы: посчитать влияние на бюджет и денежный поток. GR: следить за подзаконными актами.",
     ["finance", "grpr", "management"]),
    (r"(tariff|тариф)", "Электроэнергия для фабрики и рудника подорожает с даты вступления в силу.",
     "Энергетика и Финансы: оценить рост затрат по нашему потреблению, пересмотреть меры энергосбережения.",
     ["energy", "finance", "processing"]),
    (r"(outage|отключен|deficit|дефицит|reservoir|водохранилищ)", "Есть риск перебоев с электроснабжением.",
     "Энергетика: проверить резервные генераторы и запас топлива, согласовать графики с сетевой компанией.",
     ["energy", "processing"]),
    (r"(ransomware|phishing|malware|cyber|кибер)", "Киберугроза для ИТ-систем и систем управления производством.",
     "ИТ: проверить защиту производственной сети, обновления, резервные копии; предупредить сотрудников о фишинге.", ["it"]),
    (r"(ai-based|artificial intelligence|battery-electric|automation|remote-controlled|ore sorting)",
     "Технология, которая может повысить эффективность или безопасность.",
     "Инновации: оценить, подходит ли это для Джеруя, запросить у поставщика примеры внедрения.",
     ["analytics", "assets"]),
    (r"(protest|блокад|перекры|митинг)", "Напряжённость с местными жителями — возможны проблемы с дорогой и репутацией.",
     "GR/PR: связаться с представителями сёл и местной властью. Безопасность: следить за подъездными дорогами.",
     ["grpr", "security", "management"]),
    (r"(drought|river flow|water availability|below-normal snowpack)",
     "Меньше воды для ГЭС и фабрики.",
     "Энергетика и Экология: пересмотреть водный баланс и план выработки ГЭС на следующий сезон.",
     ["energy", "ecology", "processing"]),
    (r"(road|дорог|трасс|перевал|жол|pass ).{0,60}(reopen|restored|resumed)",
     "Проезд восстановлен.", "Логистика: перепланировать задержанные поставки.", ["procurement"]),
    (r"(snow|снег|кар |avalanche|лавин|extreme cold|мороз)",
     "Возможны ограничения на дорогах, задержки поставок и тяжёлые условия работы.",
     "Логистика: проверить состояние дорог и графики поставок. Охрана труда и посёлок: проверить "
     "готовность к морозам и лавинной опасности.", ["procurement", "mine", "camp", "ohs"]),
    (r"(customs|border)", "Меняются таможенные и пограничные процедуры для импортных грузов.",
     "Закупки: проверить, касается ли это наших маршрутов импорта.", ["procurement"]),
    (r"(spare part|запчаст|equipment|оборудован|sanction|delay)",
     "Техника и запчасти поставляются дольше или дороже.",
     "Закупки и техслужба: проверить запас критичных запчастей, сроки поставки и альтернативных поставщиков.",
     ["procurement", "assets"]),
    (r"explosive", "Возможны проблемы с поставками взрывчатки для буровзрывных работ.",
     "Рудник и Закупки: проверить запас ВВ и разрешения.", ["mine", "procurement"]),
    (r"(reagent|cyanide|реагент)", "Реагенты для фабрики дорожают.",
     "Закупки: проверить условия контрактов и запас реагентов.", ["procurement", "processing"]),
    (r"(diesel|fuel|топлив)", "Топливо для техники и транспорта дорожает.",
     "Закупки: проверить контракты и запас топлива. Финансы: обновить прогноз затрат.",
     ["procurement", "mine", "finance"]),
    (r"(policy rate|учетн)", "Меняется стоимость кредитов и доходность депозитов.",
     "Финансы: пересмотреть стоимость заимствований и размещение средств.", ["finance"]),
    (r"(exchange rate|курс)", "Двоякий эффект: выручка в долларах растёт, но импорт в долларах дорожает.",
     "Финансы: обновить оценку валютного риска. Закупки: проверить долларовые контракты.",
     ["finance", "procurement"]),
    (r"(gold price|gold prices|price of gold|gold (rose|climb|extend|rebound|fell|slip)|gold demand|demand for gold|цена на золото|mining stocks)", "Цена золота напрямую влияет на выручку.",
     "Финансы: обновить сценарии выручки. Решения о хеджировании — за ответственными специалистами.",
     ["finance", "management"]),
    (r"(tailings|environmental|экологи|pollution)", "Экологические требования ужесточаются, возможны штрафы.",
     "Экология: сравнить наши показатели с новыми требованиями. GR: дать замечания, пока идёт обсуждение.",
     ["ecology", "grpr"]),
    (r"(vocational|training)", "Станет больше обученных местных кадров.",
     "HR: рассмотреть участие в программе для набора местных работников.", ["hr"]),
    (r"(salar|wage|migration|labou?r|shortage of qualified)", "Найти работников сложнее, зарплатные ожидания растут.",
     "HR: сравнить наши зарплаты с рынком, проверить план набора.", ["hr"]),
    (r"(earthquake|землетряс|mudflow|landslide|сель)", "Природная угроза для склонов и сооружений.",
     "Геотехника: проверить данные мониторинга склонов, при необходимости осмотреть сооружения.",
     ["geotech", "ohs"]),
    (r"(agree|memorandum|договорен|signed)", "Договорённость с местными сторонами снижает социальные риски.",
     "GR/PR: контролировать выполнение обязательств и сроков.", ["grpr"]),
    (r"(modernization|модернизац|grid)", "Внешняя инфраструктура станет надёжнее.",
     "Энергетика: следить за графиком программы и её влиянием на энергоснабжение рудника.", ["energy"]),
    (r"(safety audit|inspection)", "Результат государственной проверки.",
     "Охрана труда: довести итоги до сотрудников, поддерживать документы в порядке.", ["ohs"]),
]


def assess(event) -> dict:
    """Return business impact, recommended action, wording caveat and target departments."""
    text = normalize_for_matching(f"{event['title']} {event.get('text', '')}")
    impact, action, depts = None, None, []
    for pattern, imp, act, d in RULES:
        if re.search(pattern, text):
            impact, action, depts = imp, act, d
            break
    if impact is None:
        main = max(config.CATEGORIES, key=lambda c: event.get(f"risk_{c}", 0) or 0)
        impact = f"Фактор из сферы «{config.CATEGORY_LABELS[main]}», влияние {'положительное' if event['direction'] > 0 else 'отрицательное' if event['direction'] < 0 else 'пока неясное'}."
        action = "Ответственному отделу: изучить источник и оценить значение для работы."
    caveat = ""
    status = event.get("reliability_status", "")
    etype = str(event.get("event_type", ""))
    if status == "unverified":
        caveat = "Информация не проверена — сначала уточните в официальном источнике."
        if not action.lower().startswith("провер"):
            action = "Сначала проверить информацию в официальных источниках. Если подтвердится — " + action
    elif etype.endswith("_warning"):
        caveat = "Это только предупреждение или прогноз — реальных нарушений пока нет."
    elif event["direction"] == 0:
        caveat = "Пока неясно, хорошо это или плохо — наблюдать."
    return {"business_impact": impact, "action": action, "caveat": caveat, "departments": depts}
