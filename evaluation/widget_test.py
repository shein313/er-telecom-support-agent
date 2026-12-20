"""Оффлайн-проверка виджета: кнопка «Отправить» должна работать как Enter.

Тест статический: он читает widget.js и проверяет, что кнопка отправки имеет
отдельный класс и что обработчики клика/Enter, защита от пустого сообщения и
восстановление кнопки на месте. Это ловит регрессию, из-за которой
``querySelector(".atlas-send")`` находил кнопку «Новое обращение».
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "widget" / "widget.js").read_text(encoding="utf-8")


def run():
    # Кнопка отправки имеет отдельный класс, иначе querySelector(".atlas-send")
    # находит «Новое обращение» и клик по «Отправить» ничего не делает.
    assert "atlas-submit" in JS, "у кнопки отправки нет отдельного класса"
    assert 'root.querySelector(".atlas-submit")' in JS, \
        "sendBtn не выбирает кнопку отправки"
    assert 'sendBtn.addEventListener("click", send)' in JS, \
        "нет обработчика клика по кнопке отправки"
    assert 'input.addEventListener("keydown"' in JS, "нет обработки Enter"
    assert 'if (!text || sendBtn.disabled) return;' in JS, \
        "нет защиты от пустого/повторного сообщения"
    assert "setBusy(false)" in JS, "кнопка не восстанавливается после ответа/ошибки"
    assert "setBusy(true)" in JS, "кнопка не блокируется во время ожидания"
    # Скрипт можно подключать в <head>: виджет обязан дождаться document.body,
    # иначе appendChild бросал исключение и чат молча не появлялся.
    assert "function mountWidget()" in JS, "нет отложенного монтирования виджета"
    assert "if (!document.body)" in JS, "виджет не проверяет готовность document.body"
    assert "DOMContentLoaded" in JS, "виджет не ждёт DOMContentLoaded"
    # API берётся из origin самого widget.js, а не из origin страницы клиента,
    # иначе вставка кнопки на сторонний сайт ломала запросы /chat/*.
    assert "function scriptOrigin()" in JS, "нет определения origin widget.js"
    assert "scriptOrigin() ||" in JS, "API не использует origin widget.js"
    # «Новое обращение» генерирует новый session id и сохраняет его, поэтому
    # новая переписка не смешивается с предыдущей.
    assert "crypto.randomUUID" in JS, "новое обращение не создаёт новый session id"
    assert "localStorage.setItem(SESSION_KEY, sessionId)" in JS, \
        "session id не сохраняется между сообщениями"
    print("WIDGET TEST: PASS")


if __name__ == "__main__":
    run()
