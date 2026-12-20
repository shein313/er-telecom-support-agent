"""Детерминированный учёт фактов диалога и выбор следующего шага.

Бесплатная reasoning-модель через ``openrouter/free`` не всегда удерживает
уже сообщённые клиентом данные: бот повторно спрашивает скорость, снова
советует 5 ГГц и зацикливается. Этот модуль извлекает факты из истории
(скорость, тариф, 5 ГГц, кабель, перезагрузка, шаги диагностики ТВ и LOS) и
подбирает один конкретный следующий шаг, чтобы не задавать один и тот же
вопрос дважды.

Здесь же живёт :func:`standard_step` — локальный сценарий типового обращения.
Он не обращается к сети и не зависит от LLM, поэтому типовой диалог можно
обслужить без OpenRouter. Возвращаемое значение ``(None, "answer")`` означает
«отдай ответ строго по найденному регламенту» (его формирует вызывающий код
через ``concise_answer``), а не «идти в модель».
"""
from __future__ import annotations

import re

# Скорость: «93 мбит», «93 Мбит/с», «93.5 Mbps», «93 мегабит».
_SPEED_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:мбит(?:/с|/сек)?|mbps|мегабит)", re.I)
_TARIFF_RE = re.compile(r"тариф", re.I)
_TARIFF_UNKNOWN_RE = re.compile(r"не\s+помню|не\s+знаю|самый\s+нищ|неизвестн|не\s+скажу", re.I)
_5GHZ_RE = re.compile(r"5\s*(?:ггц|ghz)|_5g\b|5g\b", re.I)
_CABLE_RE = re.compile(r"кабел", re.I)
_REBOOT_RE = re.compile(r"перезагруз|перезагрузил|перезагружал", re.I)
_WIFI_RE = re.compile(r"wi-?fi|вай-?фай", re.I)
# Шаги диагностики ТВ-приставки: питание, источник сигнала, полная перезагрузка.
_TV_POWER_RE = re.compile(
    r"не\s+гор[ия]т|индикатор|питани|не\s+включ|розетк|кнопк\w*\s+включ", re.I)
_TV_HDMI_RE = re.compile(r"hdmi|source|input|вход", re.I)
_TV_RESET_RE = re.compile(r"отключ|выключ|переподключ|30\s+секунд", re.I)

# Факты по списаниям: сумма, дата, упоминание детализации и регулярности.
# Они передаются модели в known_facts, чтобы она не спрашивала уже известное.
_AMOUNT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:руб|р\b|₽)", re.I)
_BILLING_WHEN_RE = re.compile(
    r"вчера|сегодня|позавчера|на\s+прошлой\s+неделе|"
    r"\d{1,2}\s+(?:числа|января|февраля|марта|апреля|мая|июня|июля|"
    r"августа|сентября|октября|ноября|декабря)", re.I)
_BILLING_DETAIL_RE = re.compile(r"детализац|истори\w*\s+операц|в\s+приложении", re.I)
_BILLING_REGULAR_RE = re.compile(
    r"каждый\s+месяц|регулярн|разов|единоразов|один\s+раз|каждый\s+раз", re.I)

# Шаги диагностики ТВ-приставки как упорядоченный список. Каждый шаг имеет
# уникальный маркер: по нему определяется, что этот шаг уже был предложен боту
# в текущем диалоге, поэтому следующий ответ всегда продолжает диагностику, а
# не повторяет уже показанную инструкцию. Порядок: питание -> перезагрузка ->
# другой порт/кабель. Шаг про HDMI повторно не предлагается: он входит в первый.
_TV_CONTEXT_RE = re.compile(r"приставк|телевизор|телевид|тв\b|hdmi", re.I)
_TV_STEP_SPECS = [
    (re.compile(r"индикатор", re.I),
     "Проверьте, горит ли зелёный индикатор питания на приставке и включена ли она "
     "в розетку. Если приставка включена, на пульте телевизора нажмите Source/Input "
     "и выберите вход HDMI. Появилось изображение?"),
    (re.compile(r"30\s*секунд|перезагруз", re.I),
     "Полностью отключите приставку и телевизор от розетки на 30 секунд, затем включите "
     "снова и выберите вход HDMI. Появилось изображение?"),
    (re.compile(r"друг\w*\s+(?:вход|порт|кабел)", re.I),
     "Переподключите кабель между приставкой и телевизором в другой вход HDMI "
     "(например, HDMI 1 или HDMI 2). Появилось изображение?"),
]

# Уточняющие вопросы по необъяснимому списанию. Порядок важен: сначала
# выясняется тема, затем конкретика. Каждый вопрос имеет уникальный маркер,
# по которому видно, что он уже задан, поэтому повторно он не задаётся.
_BILLING_STEP_SPECS = [
    (re.compile(r"что\s+именно\s+вызывает|списание,\s*оплата|выбор\s+тарифа", re.I),
     "Уточните, пожалуйста, что именно вызывает вопрос: списание, оплата или выбор тарифа?"),
    (re.compile(r"когда\s+произошло\s+списание|какого\s+числа\s+произошло|в\s+какую\s+дату", re.I),
     "Когда произошло списание? Укажите примерную дату или время."),
    (re.compile(r"как\s+(?:это\s+)?списание\s+отображается|одной\s+суммой\s+или\s+нескольк", re.I),
     "Как это списание отображается в детализации — одной суммой или несколькими операциями?"),
    (re.compile(r"списывается\s+ли\s+эта\s+сумма\s+регулярно|регулярно\s+или\s+это\s+разовая", re.I),
     "Списывается ли эта сумма регулярно или это разовая операция?"),
]

# Признаки свободно сформулированной жалобы на списание: именно такие
# сообщения требуют семантического понимания моделью, а не шаблона.
_BILLING_COMPLAINT_RE = re.compile(
    r"списали|списалось|списывают|сняли|удержали|не\s+покупал|не\s+заказывал|"
    r"не\s+подключал|верните|перерасч|переплат|дороже|больше\s+чем|"
    r"двойн|дважды|повторн|хотя\s+я\s+ничего|непонятн\w*\s+списан", re.I)
_BILLING_CHARGE_TOPIC_RE = re.compile(
    r"списан|списал|снял|удерж|начисл|переплат|дороже|больше\s+чем|двойн|дважды|повторн", re.I)
_BILLING_PAYMENT_TOPIC_RE = re.compile(
    r"оплат|платеж|зачисл|не\s+пришл|баланс|обещанн|сбп", re.I)
_BILLING_TARIFF_TOPIC_RE = re.compile(
    r"тариф|стоимост|сколько\s+стоит|дешев|подключить\s+тариф", re.I)
# Утверждение причины списания без подтверждения детализацией.
_BILLING_CAUSE_ASSERT_RE = re.compile(
    r"(?:причин\w*|из-за|связан\w*|скорее\s+всего|вероятно)[^.]{0,40}"
    r"(?:скидк|подписк|промо|антивирус|касперск)", re.I)

# Вопросы/советы, которые нельзя повторять, если факт уже известен.
_ASKS_SPEED_RE = re.compile(
    r"как(?:ая|ую)\s+скорост|скорост\w*\s+(?:по|у)\s+кабел|какая\s+скорость", re.I)
_ASKS_TARIFF_RE = re.compile(
    r"какой\s+(?:у\s+вас\s+)?тариф|название\s+тарифа|тариф\w*\s+подключ", re.I)
_RECOMMENDS_5GHZ_RE = re.compile(r"5\s*(?:ггц|ghz)|_5g\b|сеть\s+5", re.I)
_RECOMMENDS_REBOOT_RE = re.compile(r"перезагруз", re.I)

# Готовые тексты: используются локально, без обращения к OpenRouter.
OFFER_TEXT = "В базе знаний нет подтверждённого решения. Оформить заявку специалисту?"
ESCALATION_TEXT = "Этот вопрос требует участия специалиста. Оформить заявку?"


def extract_facts(history) -> dict:
    """Собрать уже сообщённые клиентом факты из истории диалога.

    ``history`` — список словарей ``{"role": ..., "content": ...}``. Учитываются
    только сообщения пользователя: ответы бота не должны считаться фактами.
    """
    facts = {
        "speeds": [],
        "tariff_mentioned": False,
        "tariff_unknown": False,
        "on_5ghz": False,
        "cable_mentioned": False,
        "rebooted": False,
        "wifi_mentioned": False,
        "tv_power_checked": False,
        "tv_hdmi_checked": False,
        "tv_reset_done": False,
        "billing_amounts": [],
        "billing_when_mentioned": False,
        "billing_detail_mentioned": False,
        "billing_regular_mentioned": False,
    }
    for message in history or []:
        if message.get("role") != "user":
            continue
        text = (message.get("content") or "").lower().replace("ё", "е")
        for match in _SPEED_RE.finditer(text):
            value = match.group(1).replace(",", ".")
            if value not in facts["speeds"]:
                facts["speeds"].append(value)
        if _TARIFF_RE.search(text):
            facts["tariff_mentioned"] = True
            if _TARIFF_UNKNOWN_RE.search(text):
                facts["tariff_unknown"] = True
        if _5GHZ_RE.search(text):
            facts["on_5ghz"] = True
        if _CABLE_RE.search(text):
            facts["cable_mentioned"] = True
        if _REBOOT_RE.search(text):
            facts["rebooted"] = True
        if _WIFI_RE.search(text):
            facts["wifi_mentioned"] = True
        if _TV_POWER_RE.search(text):
            facts["tv_power_checked"] = True
        if _TV_HDMI_RE.search(text):
            facts["tv_hdmi_checked"] = True
        if _TV_RESET_RE.search(text):
            facts["tv_reset_done"] = True
        for match in _AMOUNT_RE.finditer(text):
            value = match.group(1).replace(",", ".")
            if value not in facts["billing_amounts"]:
                facts["billing_amounts"].append(value)
        if _BILLING_WHEN_RE.search(text):
            facts["billing_when_mentioned"] = True
        if _BILLING_DETAIL_RE.search(text):
            facts["billing_detail_mentioned"] = True
        if _BILLING_REGULAR_RE.search(text):
            facts["billing_regular_mentioned"] = True
    return facts


def is_repeat(reply: str, history) -> bool:
    """Совпадает ли ответ с одним из предыдущих ответов бота (без учёта пробелов)."""
    def norm(value):
        return re.sub(r"\s+", " ", (value or "").lower().strip())

    target = norm(reply)
    if not target:
        return False
    return any(norm(m.get("content")) == target
               for m in history or [] if m.get("role") == "assistant")


# «Клавиатурный мусор»: последовательности соседних клавиш и повторы символов.
_KEYBOARD_MASH_RE = re.compile(
    r"qwerty|asdf|zxcv|qazwsx|йцукен|фывапр|ячсмит|"
    r"qwertyuiop|asdfghjkl|zxcvbnm|йцукенгшщз|фывапролдж|ячсмитьбю", re.I)
_NO_VOWEL_TOKEN_RE = re.compile(
    r"\b[bcdfghjklmnpqrstvwxzбвгджзйклмнпрстфхцчшщ]{5,}\b", re.I)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}", re.S)
_VOWEL_RE = re.compile(r"[аеёиоуыэюяaeiouy]", re.I)


def is_meaningless(text: str) -> bool:
    """Похоже ли сообщение на случайный набор символов без понятного смысла.

    Проверка намеренно консервативна: короткие ответы («да», «нет», «5 ггц»,
    «93 мбит») и суммы («500») считаются осмысленными. Бессмысленными
    признаются пустые сообщения, наборы без букв и цифр, «клавиатурный мусор»,
    повторы одного символа и слова без гласных.
    """
    raw = (text or "").strip()
    if not raw:
        return True
    low = raw.lower().replace("ё", "е")
    letters = re.findall(r"[a-zа-я]", low)
    digits = re.findall(r"\d", low)
    if not letters and not digits:
        return True
    if _KEYBOARD_MASH_RE.search(low):
        return True
    if _REPEAT_CHAR_RE.search(low):
        return True
    if _NO_VOWEL_TOKEN_RE.search(low):
        return True
    if letters and not _VOWEL_RE.search(low):
        return len(letters) >= 4
    return False


def is_billing_complaint(text: str) -> bool:
    """Свободно сформулированная жалоба на списание (нужно понимание LLM)."""
    return bool(_BILLING_COMPLAINT_RE.search((text or "").lower().replace("ё", "е")))


def _billing_steps_shown(history) -> set:
    """Индексы уточняющих вопросов по списанию, уже заданных ботом."""
    texts = [(m.get("content") or "").lower().replace("ё", "е")
             for m in (history or []) if m.get("role") == "assistant"]
    shown = set()
    for index, (marker, _text) in enumerate(_BILLING_STEP_SPECS):
        if any(marker.search(text) for text in texts):
            shown.add(index)
    return shown


def _billing_step_index(text: str):
    """Какой уточняющий вопрос по списанию содержит ответ (или ``None``)."""
    low = (text or "").lower().replace("ё", "е")
    for index, (marker, _text) in enumerate(_BILLING_STEP_SPECS):
        if marker.search(low):
            return index
    return None


def _billing_topic(text: str):
    """Тема обращения по оплате: charge, payment, tariff или ``None``."""
    low = (text or "").lower().replace("ё", "е")
    if _BILLING_CHARGE_TOPIC_RE.search(low):
        return "charge"
    if _BILLING_PAYMENT_TOPIC_RE.search(low):
        return "payment"
    if _BILLING_TARIFF_TOPIC_RE.search(low):
        return "tariff"
    return None


def _billing_step(facts: dict, history=None, message: str = ""):
    """Следующий уточняющий вопрос по списанию без повторов.

    Возвращает ``(reply, is_offer)``. ``reply is None`` означает, что вопрос
    относится к оплате/тарифу и обслуживается готовым ответом регламента.
    """
    shown = _billing_steps_shown(history)
    complaint = is_billing_complaint(message) or any(
        is_billing_complaint(m.get("content"))
        for m in (history or []) if m.get("role") == "user")
    if not complaint:
        if 0 not in shown:
            return _BILLING_STEP_SPECS[0][1], False
        topic = _billing_topic(message)
        if topic is None:
            for item in reversed(history or []):
                if item.get("role") == "user":
                    topic = _billing_topic(item.get("content"))
                    if topic:
                        break
        if topic != "charge":
            return None, False
    for index in (1, 2, 3):
        if index not in shown:
            return _BILLING_STEP_SPECS[index][1], False
    return OFFER_TEXT, True


def next_step(facts: dict, category: str, message: str, history=None):
    """Один конкретный следующий шаг по уже известным фактам.

    Возвращает ``(reply, is_offer)``. ``is_offer=True`` означает, что ответ
    предлагает оформить заявку, и маршрут нужно пометить как offer, чтобы
    последующее «да» считалось согласием. ``history`` нужен, чтобы не повторять
    уже показанные шаги диагностики (например, ТВ-приставки).
    """
    if category in ("tech_issue", "router_setup"):
        speed = facts["speeds"][-1] if facts["speeds"] else None
        if not speed:
            if facts["tariff_mentioned"]:
                return ("Уточните, пожалуйста, скорость по Wi-Fi и по кабелю "
                        "(загрузка и отдача) — тариф вы уже называли.", False)
            return ("Уточните, пожалуйста, скорость по Wi-Fi и по кабелю "
                    "(загрузка и отдача) и название тарифа.", False)
        if facts["on_5ghz"] and facts["cable_mentioned"]:
            return (f"Скорость {speed} Мбит/с и подключение к 5 ГГц я учёл. "
                    "Если по кабелю скорость ниже, чем по Wi-Fi, это нетипично: "
                    "проверьте, что кабель исправен и подключён в гигабитный порт роутера. "
                    "Оформить заявку на проверку линии?", True)
        if not facts["on_5ghz"]:
            return (f"Скорость {speed} Мбит/с я учёл. Подключитесь к сети Wi-Fi 5 ГГц "
                    "(обычно с названием _5G) и сравните скорость по кабелю. "
                    "Какая скорость получается по кабелю?", False)
        return (f"Скорость {speed} Мбит/с я учёл. Проверьте, что кабель исправен и "
                "подключён в гигабитный порт роутера. Оформить заявку на проверку линии?",
                True)
    if category == "tv_issue":
        return _tv_step(facts, 0, history)
    if category == "billing":
        return _billing_step(facts, history, message)
    return None, False


def _tv_steps_shown(history):
    """Индексы шагов ТВ-диагностики, которые бот уже предлагал в этом диалоге.

    Считаются только ответы бота, относящиеся к телевидению: иначе «индикатор»
    из ответа про LOS ложно засчитывался бы как шаг про питание приставки.
    """
    texts = [(m.get("content") or "").lower().replace("ё", "е")
             for m in (history or [])
             if m.get("role") == "assistant" and _TV_CONTEXT_RE.search(m.get("content") or "")]
    shown = set()
    for index, (marker, _text) in enumerate(_TV_STEP_SPECS):
        if any(marker.search(text) for text in texts):
            shown.add(index)
    return shown


def _tv_step(facts: dict, failures: int = 0, history=None):
    """Пошаговая диагностика ТВ-приставки по регламенту KB-005.

    Шаги идут строго вперёд: уже показанные боту инструкции (по истории) и
    явно выполненные клиентом действия (по фактам) не повторяются. Когда шаги
    исчерпаны, бот предлагает оформить заявку. Раньше шаг вычислялся как
    ``completed + failures``, из-за чего «ничего не помогло» и одиночное «нет»
    возвращали бота к уже пройденной инструкции.
    """
    shown = _tv_steps_shown(history)
    if facts.get("tv_power_checked"):
        shown.add(0)
    if facts.get("tv_reset_done") or facts.get("rebooted"):
        shown.add(1)
    for index, (_marker, text) in enumerate(_TV_STEP_SPECS):
        if index not in shown:
            return text, "answer"
    return OFFER_TEXT, "offer"


def _los_step(facts: dict):
    """Диагностика LOS по регламенту KB-001."""
    if not facts.get("cable_mentioned"):
        return ("LOS — индикатор потери оптического сигнала. Он горит или мигает красным? "
                "Проверьте, нет ли перегибов и повреждений оптического кабеля.", "answer")
    return ("При горящем LOS перезагрузка не помогает: нужна проверка оптической линии "
            "специалистом. Оформить заявку?", "offer")


def standard_step(facts: dict, category: str, message: str, doc_id: str | None = None,
                  failures: int = 0, history=None):
    """Локальный следующий шаг типового сценария.

    Возвращает ``(reply, action)``, где ``action`` — ``"answer"`` или
    ``"offer"``. ``reply is None`` означает «ответ формируется строго по
    регламенту вызывающим кодом» (``concise_answer``), а не обращение к LLM.
    """
    if failures >= 2:
        return OFFER_TEXT, "offer"
    if doc_id == "KB-007" or category == "escalation":
        return ESCALATION_TEXT, "offer"
    if doc_id == "KB-005" or category == "tv_issue":
        return _tv_step(facts, failures, history)
    if doc_id == "KB-001":
        return _los_step(facts)
    if doc_id == "KB-004":
        reply, is_offer = _billing_step(facts, history, message)
        return reply, ("offer" if is_offer else "answer")
    if doc_id in ("KB-003", "KB-006", "KB-008"):
        return None, "answer"
    if doc_id == "KB-002" or category in ("tech_issue", "router_setup"):
        reply, is_offer = next_step(facts, category, message)
        return reply, ("offer" if is_offer else "answer")
    return None, "answer"


def guard_reply(reply: str, facts: dict, category: str, message: str, history):
    """Заменить ответ, который повторяет уже известный вопрос или совет.

    Возвращает ``(reply, forced_offer)``. Если ответ спрашивает скорость/тариф,
    советует 5 ГГц/перезагрузку, которые клиент уже упоминал, или полностью
    повторяет предыдущий ответ, он заменяется детерминированным следующим шагом.
    """
    if not reply:
        return reply, False
    text = reply.lower().replace("ё", "е")
    repeated = is_repeat(reply, history)
    if category == "billing":
        index = _billing_step_index(text)
        shown = _billing_steps_shown(history)
        if index is not None and (index in shown or repeated):
            for nxt in range(index + 1, len(_BILLING_STEP_SPECS)):
                if nxt not in shown:
                    return _BILLING_STEP_SPECS[nxt][1], False
            return OFFER_TEXT, True
        if _BILLING_CAUSE_ASSERT_RE.search(text) and "?" not in text:
            replacement, is_offer = _billing_step(facts, history, message)
            if replacement:
                return replacement, is_offer
        if repeated:
            replacement, is_offer = _billing_step(facts, history, message)
            if replacement:
                return replacement, is_offer
            return ("Похоже, мы уже обсуждали этот шаг. Чтобы не повторяться, "
                    "оформить заявку специалисту?", True)
        return reply, False
    asks_speed = bool(_ASKS_SPEED_RE.search(text))
    asks_tariff = bool(_ASKS_TARIFF_RE.search(text))
    recommends_5ghz = bool(_RECOMMENDS_5GHZ_RE.search(text))
    recommends_reboot = bool(_RECOMMENDS_REBOOT_RE.search(text))
    if ((facts["speeds"] and asks_speed)
            or (facts["tariff_mentioned"] and asks_tariff)
            or (facts["on_5ghz"] and recommends_5ghz)
            or (facts["rebooted"] and recommends_reboot)
            or repeated):
        replacement, is_offer = next_step(facts, category, message, history)
        if replacement:
            return replacement, is_offer
        if repeated:
            # Нет отдельного сценария, но ответ уже звучал: не повторяем его,
            # а предлагаем передать вопрос специалисту.
            return ("Похоже, мы уже обсуждали этот шаг. Чтобы не повторяться, "
                    "оформить заявку специалисту?", True)
    return reply, False
