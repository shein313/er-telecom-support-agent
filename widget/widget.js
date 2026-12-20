/*
 * Atlas CRM support widget — a dependency-free embeddable chat bubble.
 *
 * Embed on any page:
 *   <script src="https://your-host/widget.js"
 *           data-api="https://your-host"
 *           data-title="Поддержка ЭР-Телеком"></script>
 *
 * It renders a floating button, a chat panel, streams replies in word by word,
 * and shows a distinct state once a conversation is escalated to a human.
 */
(function () {
  "use strict";

  var script = document.currentScript;

  // Хост API. Если data-api не задан, берём origin самого widget.js, а не
  // origin страницы: при вставке кнопки на сторонний сайт location.origin
  // указывал на сайт клиента, и запросы /chat/* уходили в 404 — чат «не
  // появлялся». На /demo оба варианта совпадают.
  function scriptOrigin() {
    if (!script || !script.src) return "";
    try {
      return new URL(script.src, window.location.href).origin;
    } catch (e) {
      return "";
    }
  }

  var API =
    (script && script.getAttribute("data-api")) ||
    window.ATLAS_WIDGET_API ||
    scriptOrigin() ||
    window.location.origin;
  var TITLE = (script && script.getAttribute("data-title")) || "Поддержка ЭР-Телеком";
  var GREETING =
    (script && script.getAttribute("data-greeting")) ||
    "Здравствуйте! Я виртуальный помощник ЭР-Телеком. Задайте вопрос об интернете, Wi-Fi, телевидении, оплате или тарифах.";

  // Сколько ждём ответ сервера, прежде чем показать ошибку. Без этого при
  // зависшем соединении кнопка оставалась заблокированной навсегда.
  var REQUEST_TIMEOUT_MS = 60000;

  // A stable per-browser session id so a returning visitor keeps their thread.
  // localStorage может быть недоступен (приватный режим, запрет хранилища):
  // тогда работаем без сохранения, но виджет не падает.
  var SESSION_KEY = "er_telecom_support_session";
  var sessionId = null;
  try {
    sessionId = localStorage.getItem(SESSION_KEY);
  } catch (e) {
    sessionId = null;
  }
  if (!sessionId) {
    sessionId =
      "web-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
    try {
      localStorage.setItem(SESSION_KEY, sessionId);
    } catch (e) {
      /* хранилище недоступно — сессия живёт только до перезагрузки */
    }
  }

  var escalated = false;

  // ---- Styles -------------------------------------------------------------
  var css = `
  .atlas-w * { box-sizing: border-box; }
  .atlas-w {
    --blue: #2563eb; --ink: #18181b; --muted: #71717a;
    --line: #e4e4e7; --bg: #ffffff; --soft: #f4f4f5;
    position: fixed; bottom: 20px; right: 20px; z-index: 2147483000;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  .atlas-bubble {
    width: 56px; height: 56px; border-radius: 50%; border: none; cursor: pointer;
    background: var(--blue); color: #fff; box-shadow: 0 8px 24px rgba(37,99,235,.35);
    display: grid; place-items: center; transition: transform .15s ease;
  }
  .atlas-bubble:hover { transform: translateY(-2px); }
  .atlas-bubble svg { width: 26px; height: 26px; }
  .atlas-panel {
    position: absolute; bottom: 72px; right: 0; width: 360px; max-width: calc(100vw - 40px);
    height: 520px; max-height: calc(100vh - 120px); background: var(--bg);
    border: 1px solid var(--line); border-radius: 16px; overflow: hidden;
    box-shadow: 0 20px 48px rgba(0,0,0,.18); display: none; flex-direction: column;
  }
  .atlas-panel.open { display: flex; }
  .atlas-head {
    padding: 14px 16px; border-bottom: 1px solid var(--line); display: flex;
    align-items: center; gap: 10px;
  }
  .atlas-dot { width: 9px; height: 9px; border-radius: 50%; background: #22c55e; }
  .atlas-head h3 { margin: 0; font-size: 15px; color: var(--ink); font-weight: 600; }
  .atlas-head small { color: var(--muted); font-size: 12px; }
  .atlas-x { margin-left: auto; border: none; background: none; cursor: pointer; color: var(--muted); font-size: 20px; line-height: 1; }
  .atlas-log { flex: 1; min-height: 0; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; background: var(--soft); }
  .atlas-msg { max-width: 82%; padding: 10px 12px; border-radius: 12px; font-size: 14px; line-height: 1.45; white-space: pre-wrap; word-wrap: break-word; overflow-wrap: anywhere; }
  .atlas-msg.user { align-self: flex-end; background: var(--blue); color: #fff; border-bottom-right-radius: 4px; }
  .atlas-msg.bot { align-self: flex-start; background: #fff; color: var(--ink); border: 1px solid var(--line); border-bottom-left-radius: 4px; }
  .atlas-cite { margin-top: 6px; font-size: 11px; color: var(--muted); }
  .atlas-cite span { display: inline-block; background: var(--soft); border: 1px solid var(--line); border-radius: 6px; padding: 1px 6px; margin: 2px 4px 0 0; }
  .atlas-banner { align-self: center; background: #fef3c7; color: #92400e; border: 1px solid #fde68a; font-size: 12.5px; padding: 8px 12px; border-radius: 10px; text-align: center; }
  .atlas-typing { align-self: flex-start; display: flex; gap: 4px; padding: 12px; }
  .atlas-typing i { width: 7px; height: 7px; background: var(--muted); border-radius: 50%; opacity: .4; animation: atlas-b 1s infinite; }
  .atlas-typing i:nth-child(2){ animation-delay:.15s } .atlas-typing i:nth-child(3){ animation-delay:.3s }
  @keyframes atlas-b { 0%,60%,100%{ transform: translateY(0); opacity:.4 } 30%{ transform: translateY(-4px); opacity:1 } }
  .atlas-foot { border-top: 1px solid var(--line); padding: 10px; display: flex; gap: 8px; background: #fff; }
  .atlas-foot input { flex: 1; border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; font-size: 14px; outline: none; }
  .atlas-foot input:focus { border-color: var(--blue); }
  .atlas-send { border: none; background: var(--blue); color: #fff; border-radius: 10px; padding: 0 14px; cursor: pointer; font-weight: 600; }
  .atlas-send:disabled { opacity: .5; cursor: default; }
  `;
  var styleEl = document.createElement("style");
  styleEl.textContent = css;
  document.head.appendChild(styleEl);

  // ---- DOM ----------------------------------------------------------------
  var root = document.createElement("div");
  root.className = "atlas-w";
  root.innerHTML =
    '<div class="atlas-panel" role="dialog" aria-label="' + escapeHtml(TITLE) + '">' +
      '<div class="atlas-head"><span class="atlas-dot"></span>' +
        '<div><h3>' + escapeHtml(TITLE) + '</h3><small>Виртуальный помощник ЭР-Телеком</small></div>' +
        '<button class="atlas-x" aria-label="Close">&times;</button></div>' +
      '<div class="atlas-log"></div>' +
      '<div class="atlas-foot"><button type="button" class="atlas-send atlas-new">Новое обращение</button><button type="button" class="atlas-send atlas-status" hidden>Статус заявки</button></div>' +
      '<div class="atlas-foot">' +
        '<input type="text" placeholder="Введите сообщение..." aria-label="Message" />' +
        '<button type="button" class="atlas-send atlas-submit">Отправить</button></div>' +
    '</div>' +
    '<button class="atlas-bubble" aria-label="Open support chat">' +
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>' +
    '</button>';

  // Скрипт часто подключают в <head>: к моменту выполнения document.body ещё
  // null, и appendChild бросал исключение — виджет молча не появлялся.
  function mountWidget() {
    if (!document.body) {
      document.addEventListener("DOMContentLoaded", mountWidget, { once: true });
      return;
    }
    document.body.appendChild(root);
  }
  mountWidget();

  var panel = root.querySelector(".atlas-panel");
  var bubble = root.querySelector(".atlas-bubble");
  var closeBtn = root.querySelector(".atlas-x");
  var log = root.querySelector(".atlas-log");
  var input = root.querySelector("input");
  // Отдельный класс: иначе querySelector(".atlas-send") находит кнопку
  // «Новое обращение», и клик по «Отправить» ничего не делает.
  var sendBtn = root.querySelector(".atlas-submit");

  var newBtn = root.querySelector(".atlas-new");
  var statusBtn = root.querySelector(".atlas-status");
  newBtn.addEventListener("click", function () {
    if (sendBtn.disabled) return;
    sessionId = "web-" + (window.crypto && crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));
    try {
      localStorage.setItem(SESSION_KEY, sessionId);
    } catch (e) {
      /* хранилище недоступно — новая сессия живёт до перезагрузки */
    }
    escalated = false; statusBtn.hidden = true;
    input.placeholder = "Введите сообщение...";
    addBanner("Начато новое обращение. Предыдущая переписка сохранена на сервере.");
    input.focus();
  });
  statusBtn.addEventListener("click", function () { input.value = "Какой статус моей заявки?"; send(); });
  var opened = false;
  var historyLoaded = false;

  // Восстанавливаем переписку при первом открытии: сервер хранит историю
  // сессии, поэтому после перезагрузки страницы диалог не начинается с нуля.
  function loadHistory(done) {
    if (historyLoaded) { done(); return; }
    historyLoaded = true;
    fetch(API.replace(/\/$/, "") + "/chat/" + encodeURIComponent(sessionId) + "/history")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        var messages = (data && data.messages) || [];
        if (messages.length) {
          messages.forEach(function (m) {
            if (m.role === "user") addUser(m.content);
            else addBot(m.content, m.citations || [], true);
          });
          if (data.escalated) {
            escalated = true;
            input.placeholder = "Дополните заявку или задайте вопрос о статусе";
            statusBtn.hidden = false;
          }
        } else {
          addBot(GREETING, [], true);
        }
        done();
      })
      .catch(function () {
        // История недоступна — показываем приветствие, чат продолжает работать.
        addBot(GREETING, [], true);
        done();
      });
  }

  function toggle() {
    panel.classList.toggle("open");
    if (!opened && panel.classList.contains("open")) {
      opened = true;
      loadHistory(function () { input.focus(); });
    }
    if (panel.classList.contains("open")) input.focus();
  }
  bubble.addEventListener("click", toggle);
  closeBtn.addEventListener("click", function () { panel.classList.remove("open"); });

  function scroll() { log.scrollTop = log.scrollHeight; }

  function addUser(text) {
    var el = document.createElement("div");
    el.className = "atlas-msg user";
    el.textContent = String(text == null ? "" : text);
    log.appendChild(el);
    scroll();
  }

  function addBot(text, citations, instant) {
    var el = document.createElement("div");
    el.className = "atlas-msg bot";
    log.appendChild(el);
    var full = String(text == null ? "" : text);

    function appendCitations() {
      if (citations && citations.length) {
        var c = document.createElement("div");
        c.className = "atlas-cite";
        c.innerHTML = "Источники: " + citations.map(function (x) {
          return "<span>" + escapeHtml((x.article_title || "") + " > " + (x.section || "")) + "</span>";
        }).join("");
        el.appendChild(c);
        scroll();
      }
    }

    if (instant) {
      el.textContent = full;
      appendCitations();
      scroll();
      return;
    }

    // Stream the text in word by word for a live feel. Длинные ответы не
    // должны «печататься» минуту: держим общее время около 1.2 секунды.
    var words = full.split(" ");
    var delay = Math.max(4, Math.min(18, Math.round(1200 / Math.max(1, words.length))));
    var i = 0;
    (function step() {
      el.textContent = words.slice(0, i + 1).join(" ");
      scroll();
      i++;
      if (i < words.length) {
        setTimeout(step, delay);
      } else {
        appendCitations();
      }
    })();
  }

  function addBanner(text) {
    var el = document.createElement("div");
    el.className = "atlas-banner";
    el.textContent = text;
    log.appendChild(el);
    scroll();
  }

  function showTyping() {
    var t = document.createElement("div");
    t.className = "atlas-typing";
    t.innerHTML = "<i></i><i></i><i></i>";
    log.appendChild(t);
    scroll();
    return t;
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "\u0026amp;", "<": "\u0026lt;", ">": "\u0026gt;", '"': "\u0026quot;", "'": "\u0026#39;" }[c];
    });
  }

  function setBusy(busy) {
    // Поле ввода не блокируем: при долгом ответе пользователь может набрать
    // следующее сообщение. От повторной отправки защищает sendBtn.disabled.
    sendBtn.disabled = busy;
    newBtn.disabled = busy; statusBtn.disabled = busy;
  }

  function send() {
    var text = input.value.trim();
    if (!text || sendBtn.disabled) return;
    addUser(text);
    input.value = "";
    setBusy(true);
    var typing = showTyping();

    var controller = null;
    var timer = null;
    var options = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    };
    if (typeof AbortController !== "undefined") {
      controller = new AbortController();
      options.signal = controller.signal;
      timer = setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS);
    }

    fetch(API.replace(/\/$/, "") + "/chat/" + encodeURIComponent(sessionId), options)
      .then(function (r) {
        if (!r.ok) {
          // Сервер может ответить HTML (502/504 от прокси) — не пытаемся
          // разобрать это как JSON, а показываем понятную причину.
          return r.text().then(function (body) {
            var detail = "";
            try { detail = JSON.parse(body).detail || ""; } catch (e) { detail = ""; }
            throw new Error(detail || ("HTTP " + r.status));
          });
        }
        return r.json();
      })
      .then(function (data) {
        if (timer) clearTimeout(timer);
        typing.remove();
        addBot(data.reply, data.citations || []);
        if (data.escalated && !escalated) {
          escalated = true;
          input.placeholder = "Дополните заявку или задайте вопрос о статусе";
          statusBtn.hidden = false;
        }
        setBusy(false);
        input.focus();
      })
      .catch(function (err) {
        if (timer) clearTimeout(timer);
        typing.remove();
        var message;
        if (err && err.name === "AbortError") {
          message = "Сервер не ответил за " + Math.round(REQUEST_TIMEOUT_MS / 1000) +
            " секунд. Проверьте соединение и попробуйте ещё раз.";
        } else {
          message = "Не удалось связаться с сервером. Попробуйте ещё раз. (" +
            (err && err.message ? err.message : "ошибка сети") + ")";
        }
        addBot(message, []);
        setBusy(false);
        input.focus();
      });
  }

  sendBtn.addEventListener("click", send);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter") { e.preventDefault(); send(); }
  });
})();
