"""ER-Telecom first-line support pipeline: category router + filtered TF-IDF RAG."""
from __future__ import annotations
import contextvars, json, logging, os, re, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from . import config, escalation, store

log=logging.getLogger("er_telecom.pipeline")
ROOT=Path(__file__).resolve().parent.parent
KB_PATH=ROOT/"data"/"knowledge_base.json"
CATEGORIES={"tech_issue","tv_issue","router_setup","billing","escalation","incomplete_query","out_of_scope"}

# --- Filtered RAG: карта «категория Router -> регламенты базы знаний» --------
# В текущей базе (data/knowledge_base.json) документы имеют такую семантику:
#   KB-001, KB-002          — технические проблемы (LOS, низкая скорость);
#   KB-003, KB-004, KB-008  — оплата, списания, тарифы;
#   KB-005                  — телевидение (ТВ-приставка);
#   KB-006                  — настройка роутера (пароль/доступ к Wi-Fi);
#   KB-007                  — эскалация (расторжение, возврат, аварии).
# Поэтому RAG фильтруется по doc_id: модель получает только те регламенты,
# которые соответствуют категории, определенной Router-ом.
CATEGORY_DOC_MAP={
    "tech_issue":("KB-001","KB-002"),
    "router_setup":("KB-006",),
    "tv_issue":("KB-005",),
    "billing":("KB-003","KB-004","KB-008"),
    "escalation":("KB-007",),
}

# Термины эвристического Router-а (работает без LLM и как fallback классификатора).
_ESCALATION_TERMS=("расторг","верните деньги","вернуть деньги","возврат","перерасчет",
    "живого оператора","живой оператор","живого человека","оператор","искрит","искрение",
    "оголен","щиток","оборвали провод","торчат провода","обрыв кабеля","авария")
_INCOMPLETE_TERMS=("ничего не работает","все висит","почините срочно","вопрос по оплате",
    "не могу сказать","что-то сломалось")
# Отрицание «без телевидения / без ТВ» — это вопрос о тарифе, а не проблема ТВ.
_TV_NEGATION=re.compile(r"без\s+(?:телевидени\w*|тв\b|телевизор\w*|тв-?канал\w*|каналов)")
_TV_TERMS=("нет сигнала","приставк","телевизор","телевиден","канал","hdmi","source","input")
_ROUTER_TERMS=("пароль","192.168.","настройк","админк","admin","reset","веб-интерфейс","ssid")
_BILLING_PAYMENT_TERMS=("оплат","платеж","списал","списан","баланс","обещанн","сбп","подписк",
    "неуплат","в долг","начислен","счет","счёт","удержан","квитанц","деньги","денег")
_TECH_TERMS=("скорост","wi-fi","wifi","los","кабел","мбит","грузятся сайты","сигнал","оптик",
    "патч-корд","перезагруз","лампочк","индикатор","провод","не работает")
_BILLING_TARIFF_TERMS=("тариф","дешев","стоимость интернета","сколько стоит","абонентская плата",
    "аренда","аренд","подключить тариф","быстрый тариф")
_OUT_OF_SCOPE_TERMS=("погода","борщ","переведи","рецепт","напиши код","код на","python","javascript",
    "анекдот","стихи")

_KNOWN_DOC_IDS=frozenset({"KB-001","KB-002","KB-003","KB-004","KB-005","KB-006","KB-007","KB-008"})

# Верхняя граница бюджета ответа. Бесплатные reasoning-модели тратят заметную
# часть токенов на рассуждение, поэтому при пустом content запрос повторяется
# с удвоенным max_tokens, но не выше этого предела.
_MAX_COMPLETION_TOKENS=2048

# --- Метрики LLM на один ход диалога -----------------------------------------
# ContextVar, а не атрибут агента: FastAPI обрабатывает запросы в пуле потоков,
# и общий счётчик на глобальном агенте смешал бы параллельные диалоги.
_LLM_METRICS=contextvars.ContextVar("llm_metrics",default=None)


def start_llm_metrics():
    """Начать сбор метрик LLM для текущего хода диалога."""
    metrics={"calls":0,"attempts":0,"retries":0,"seconds":0.0,"by_stage":{}}
    _LLM_METRICS.set(metrics)
    return metrics


def get_llm_metrics():
    """Метрики текущего хода (или ``None`` вне обработки сообщения)."""
    return _LLM_METRICS.get()


_LAST_LLM_METRICS=contextvars.ContextVar("last_llm_metrics",default=None)


def reset_llm_metrics():
    """Сбросить активные метрики, сохранив их как метрики последнего хода."""
    _LAST_LLM_METRICS.set(_LLM_METRICS.get())
    _LLM_METRICS.set(None)


def get_last_llm_metrics():
    """Метрики последнего завершённого хода диалога."""
    return _LAST_LLM_METRICS.get()


def _record_llm(stage,seconds,attempts):
    metrics=_LLM_METRICS.get()
    if metrics is None or attempts<=0:
        return
    metrics["calls"]+=1
    metrics["attempts"]+=attempts
    metrics["retries"]+=max(0,attempts-1)
    metrics["seconds"]+=seconds
    stage_stats=metrics["by_stage"].setdefault(
        stage,{"calls":0,"attempts":0,"seconds":0.0})
    stage_stats["calls"]+=1
    stage_stats["attempts"]+=attempts
    stage_stats["seconds"]+=seconds


def _llm_budget_exceeded():
    """Исчерпан ли бюджет попыток LLM на текущий ход диалога."""
    metrics=_LLM_METRICS.get()
    if metrics is None:
        return False
    return metrics["attempts"]>=config.MAX_LLM_CALLS_PER_TURN


class EmptyCompletionError(ValueError):
    """Ответ модели пуст: reasoning-модель потратила бюджет или вернула отказ."""

    def __init__(self,message,*,finish_reason=None,has_reasoning=False,refusal=None):
        super().__init__(message)
        self.finish_reason=finish_reason
        self.has_reasoning=has_reasoning
        self.refusal=refusal


def _content_to_text(content) -> str:
    """Привести ``message.content`` к строке.

    OpenRouter/OpenAI отдают content строкой, списком строк или списком частей
    ``[{"type": "text", "text": "..."}]``. Части reasoning/thinking в ответ
    клиенту не входят: если их подмешать, JSON-разбор сломается.
    """
    if content is None:
        return ""
    if isinstance(content,str):
        return content.strip()
    if isinstance(content,(list,tuple)):
        parts=[]
        for part in content:
            if isinstance(part,str):
                parts.append(part)
                continue
            if isinstance(part,dict):
                ptype=part.get("type")
                ptext=part.get("text")
            else:
                ptype=getattr(part,"type",None)
                ptext=getattr(part,"text",None)
            if ptype in ("reasoning","thinking","analysis"):
                continue
            if ptext:
                parts.append(str(ptext))
        return "".join(parts).strip()
    return str(content).strip()


def _extract_content(response) -> str:
    """Достать текст ответа модели; пустой ответ — это ошибка, а не «норма».

    Провайдеры OpenRouter могут вернуть ``content`` строкой или списком частей
    (``[{"type": "text", "text": "..."}]``). Оба варианта приводятся к строке,
    иначе JSON-разбор получил бы Python-repr списка. Если content пуст, ошибка
    описывает причину (finish_reason, reasoning, refusal), чтобы в логах было
    видно, почему бесплатная reasoning-модель не дала ответ.
    """
    try:
        choice=response.choices[0]
        message=choice.message
    except (AttributeError,IndexError,TypeError) as exc:
        raise ValueError("unexpected completion structure") from exc
    content=getattr(message,"content",None)
    finish_reason=getattr(choice,"finish_reason",None)
    refusal=getattr(message,"refusal",None)
    reasoning=getattr(message,"reasoning",None)
    text=_content_to_text(content)
    if not text:
        details=[]
        if finish_reason:
            details.append(f"finish_reason={finish_reason}")
        if refusal:
            details.append("refusal")
        if reasoning:
            details.append("reasoning-only")
        if content is not None:
            details.append(f"content_type={type(content).__name__}")
        suffix=f" ({', '.join(details)})" if details else ""
        raise EmptyCompletionError("empty completion"+suffix,
                                   finish_reason=finish_reason,
                                   has_reasoning=bool(reasoning),
                                   refusal=refusal)
    return text


def parse_json_object(raw) -> dict[str,Any]:
    """Разобрать JSON-ответ модели: ```json-обёртки, лишний текст, пустая строка.

    Модели через OpenRouter не всегда отдают «чистый» JSON даже в JSON-режиме,
    поэтому разбор делается терпимым к обёрткам, но строгим к содержимому:
    любая ошибка приводит к ``ValueError`` и переходу на локальный RAG.
    """
    if raw is None:
        raise ValueError("empty model response")
    text=str(raw).strip().lstrip("\ufeff")
    if not text:
        raise ValueError("empty model response")
    if text.startswith("```"):
        text=re.sub(r"^```[a-zA-Z0-9_-]*\s*","",text)
        text=re.sub(r"\s*```$","",text).strip()
    try:
        data=json.loads(text)
    except json.JSONDecodeError:
        # raw_decode берёт первый корректный JSON-объект и игнорирует хвост
        # (reasoning-модели иногда дописывают пояснение после JSON).
        start=text.find("{")
        if start==-1:
            raise ValueError("invalid JSON in model response")
        try:
            data,_=json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in model response: {exc.msg}") from exc
    if not isinstance(data,dict):
        raise ValueError("model response is not a JSON object")
    return data


# HTTP-статусы, при которых запрос имеет смысл повторить: лимит частоты,
# перегрузка провайдера, таймаут шлюза. 401/402/403/404/400/422 — не временные.
_TRANSIENT_STATUS=frozenset({408,409,429,500,502,503,504})
_TRANSIENT_ERROR_NAMES=frozenset({"APIConnectionError","APITimeoutError",
                                  "InternalServerError","RateLimitError"})


def _status_code(exc: Exception):
    """HTTP-статус ошибки OpenRouter/OpenAI SDK, если он есть."""
    code=getattr(exc,"status_code",None)
    if code is None:
        code=getattr(getattr(exc,"response",None),"status_code",None)
    try:
        return int(code) if code is not None else None
    except (TypeError,ValueError):
        return None


def _is_transient_error(exc: Exception) -> bool:
    """Временная ли ошибка: 429/5xx, обрыв соединения или таймаут."""
    if _status_code(exc) in _TRANSIENT_STATUS:
        return True
    return type(exc).__name__ in _TRANSIENT_ERROR_NAMES


def _retry_after_seconds(exc: Exception):
    """Сколько секунд просит подождать сервер (заголовок Retry-After)."""
    headers=getattr(getattr(exc,"response",None),"headers",None)
    if not headers:
        return None
    try:
        value=headers.get("retry-after")
    except Exception:
        return None
    if value is None:
        return None
    try:
        return max(0.0,float(value))
    except (TypeError,ValueError):
        return None


def _describe_error(exc: Exception) -> str:
    """Короткое описание ошибки для логов: имя класса, HTTP-статус и причина."""
    code=_status_code(exc)
    name=type(exc).__name__
    if code is not None:
        return f"{name}({code})"
    message=str(exc).strip()
    return f"{name}: {message[:200]}" if message else name


def _is_response_format_error(exc: Exception) -> bool:
    """Похоже ли, что модель/провайдер не поддерживает response_format.

    Нельзя путать это с другими 400/404: у ``openrouter/free`` ответ
    «No endpoints found» (404) означает, что бесплатные модели недоступны,
    и повтор без JSON-режима ничего не исправит. Поэтому 404 никогда не
    считается ошибкой JSON-режима, а 400 — только если причина не названа
    явно (модель, длина контекста, max_tokens, temperature).
    """
    message=str(exc).lower()
    if any(x in message for x in ("response_format","json_object","json mode","structured output")):
        return True
    code=_status_code(exc)
    if code==422:
        return True
    if code==400:
        other=("model not found","invalid model","context length","maximum context",
               "max_tokens","temperature","no endpoints")
        return not any(x in message for x in other)
    return False


def _is_duplicate_charge(text: str) -> bool:
    """Detect an explicit duplicate/repeated payment that requires a human review."""
    t = (text or "").lower().replace("ё", "е")
    payment_terms = r"(?:списан\w*|снят\w*|удержан\w*|платеж\w*|оплат\w*|деньг\w*|средств\w*)"
    duplicate_terms = r"(?:дважды|два раза|2 раза|повторн\w*|двойн\w*)"
    return bool(
        re.search(rf"{payment_terms}.{{0,60}}{duplicate_terms}", t)
        or re.search(rf"{duplicate_terms}.{{0,60}}{payment_terms}", t)
        or re.search(r"двойн\w* списан\w*", t)
        or re.search(r"повторн\w* списан\w*", t)
    )

@dataclass
class Turn:
    reply:str
    intent:str
    sentiment:float
    route:str
    escalated:bool=False
    ticket:dict[str,Any]|None=None
    citations:list[dict[str,Any]]=field(default_factory=list)
    guardrail:str=""
    session_state:str="open"

class TelecomAgent:
    def __init__(self):
        self.docs=json.loads(KB_PATH.read_text(encoding="utf-8"))
        self.client=None
        # None — режим JSON ещё не проверен; False — провайдер его отверг.
        self._json_mode_supported=None
        if config.OPENROUTER_API_KEY:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("Установите зависимости командой: pip install -r requirements.txt") from exc
            # Повторы выполняет _create_completion, поэтому встроенные повторы
            # SDK отключены: иначе число попыток и общий таймаут непредсказуемы.
            self.client=OpenAI(base_url=config.OPENROUTER_BASE_URL,api_key=config.OPENROUTER_API_KEY,
                               max_retries=0)
        self.vectorizer=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
        self.doc_vectors=self.vectorizer.fit_transform([d["title"]+". "+d["content"] for d in self.docs])

    def classify(self,text:str,history:list[dict[str,str]])->dict[str,Any]:
        if not self.client:
            return self._heuristic(text)
        system=("Ты классификатор обращений первой линии поддержки ЭР-Телеком. "
        "Верни только JSON: category, sentiment, reason. category строго одно из: "
        "tech_issue, tv_issue, router_setup, billing, escalation, incomplete_query, out_of_scope. "
        "escalation: расторжение, возврат денег, перерасчет, опасные провода/щитки, требование оператора. "
        "incomplete_query: слишком мало деталей для диагностики. out_of_scope: вопрос не об услугах связи. "
        "tech_issue: интернет, скорость, Wi-Fi; tv_issue: ТВ/приставка; router_setup: пароль/настройки роутера; "
        "billing: платежи/списания/обещанный платеж/выбор и стоимость тарифов. "
        "sentiment — число от -1 до 1.")
        msgs=[{"role":"system","content":system}]
        msgs.extend(history[-4:])
        msgs.append({"role":"user","content":text})
        try:
            # Классификация — это крошечный JSON. 200 токенов достаточно, а
            # повтор с удвоением здесь вреден: у Router-а есть детерминированный
            # эвристический fallback, поэтому ждать второй ответ модели незачем.
            data=self.chat_json(msgs,temperature=0,max_tokens=200,
                                retry_on_length=False,stage="router")
            cat=str(data.get("category","incomplete_query")).strip().lower()
            if cat not in CATEGORIES: cat=self._heuristic(text)["category"]
            try: sent=max(-1.0,min(1.0,float(data.get("sentiment",0))))
            except (TypeError,ValueError): sent=0.0
            return {"category":cat,"sentiment":sent,"reason":str(data.get("reason",""))}
        except Exception as exc:
            log.warning("Router classification failed; heuristic fallback: %s",_describe_error(exc))
            return self._heuristic(text)

    def _create_completion(self,*,stage="completion",**kwargs):
        """Один запрос chat/completions с ограниченными повторами.

        Повторяются только временные ошибки (429, 5xx, таймаут, обрыв связи).
        401/402/403/404/400/422 не повторяются: это ключ, баланс, отсутствие
        бесплатных моделей или неверные параметры — вызывающий код сразу
        переходит на локальный RAG. Общий бюджет попыток на ход диалога
        ограничен ``config.MAX_LLM_CALLS_PER_TURN``.
        """
        attempts=max(0,config.OPENROUTER_MAX_RETRIES)+1
        last_exc=None
        attempts_made=0
        started=time.perf_counter()
        try:
            for attempt in range(attempts):
                if _llm_budget_exceeded():
                    raise RuntimeError("LLM call budget exceeded for this turn")
                attempts_made+=1
                try:
                    return self.client.chat.completions.create(**kwargs)
                except Exception as exc:
                    last_exc=exc
                    if attempt+1>=attempts or not _is_transient_error(exc):
                        raise
                    delay=_retry_after_seconds(exc)
                    if delay is None:
                        delay=config.OPENROUTER_RETRY_BACKOFF*(2**attempt)
                    delay=min(max(delay,0.0),5.0)
                    log.warning("OpenRouter transient error %s; retry %d/%d in %.1fs",
                                _describe_error(exc),attempt+1,attempts-1,delay)
                    time.sleep(delay)
            raise last_exc  # pragma: no cover
        finally:
            _record_llm(stage,time.perf_counter()-started,attempts_made)

    def chat_json(self,messages,*,temperature=0.0,max_tokens=600,timeout=None,
                  retry_on_length=True,stage="json")->dict[str,Any]:
        """Запрос к OpenRouter с надёжным разбором JSON.

        Сначала используется ``response_format={"type":"json_object"}``. Если
        модель/провайдер его не поддерживает (HTTP 400/422 с упоминанием
        response_format), запрос повторяется без JSON-режима, а ответ
        разбирается вручную. Результат запоминается, чтобы не тратить лимит
        бесплатных моделей на заведомо неудачный параметр. Если reasoning-модель
        потратила весь бюджет на рассуждение (``finish_reason=length`` и пустой
        content), запрос повторяется **один раз** с увеличенным ``max_tokens``;
        для Router-а повтор отключается (``retry_on_length=False``), потому что
        у классификатора есть эвристический fallback. Сетевые ошибки, пустой
        ответ и битый JSON дают ``ValueError`` — вызывающий код обязан перейти
        на локальный RAG, а не ронять чат.
        """
        if not self.client:
            raise RuntimeError("OpenRouter client is not configured")
        timeout=config.OPENROUTER_TIMEOUT if timeout is None else timeout
        base=dict(model=config.OPENROUTER_MODEL,messages=messages,
                  temperature=temperature,max_tokens=max_tokens,timeout=timeout)

        def request():
            if self._json_mode_supported is False:
                return self._create_completion(**base,stage=stage)
            try:
                response=self._create_completion(**base,response_format={"type":"json_object"},
                                                 stage=stage)
                self._json_mode_supported=True
                return response
            except Exception as exc:
                if not _is_response_format_error(exc):
                    raise
                log.info("response_format is not supported (%s); retrying without JSON mode",
                         _describe_error(exc))
                self._json_mode_supported=False
                return self._create_completion(**base,stage=stage)

        response=request()
        try:
            return parse_json_object(_extract_content(response))
        except EmptyCompletionError as exc:
            if (retry_on_length and exc.finish_reason=="length"
                    and base["max_tokens"]<_MAX_COMPLETION_TOKENS):
                base["max_tokens"]=min(base["max_tokens"]*2,_MAX_COMPLETION_TOKENS)
                log.info("empty completion (finish_reason=length); retrying with max_tokens=%d",
                         base["max_tokens"])
                return parse_json_object(_extract_content(request()))
            raise

    def chat_text(self,messages,*,temperature=0.1,max_tokens=350,timeout=None,
                  retry_on_length=True,stage="text")->str:
        """Запрос к OpenRouter без JSON-режима; пустой ответ — ``ValueError``.

        Если reasoning-модель потратила бюджет на рассуждение, запрос
        повторяется один раз с увеличенным ``max_tokens``.
        """
        if not self.client:
            raise RuntimeError("OpenRouter client is not configured")
        timeout=config.OPENROUTER_TIMEOUT if timeout is None else timeout
        kwargs=dict(model=config.OPENROUTER_MODEL,messages=messages,
                    temperature=temperature,max_tokens=max_tokens,timeout=timeout)
        response=self._create_completion(**kwargs,stage=stage)
        try:
            return _extract_content(response).strip()
        except EmptyCompletionError as exc:
            if (retry_on_length and exc.finish_reason=="length"
                    and kwargs["max_tokens"]<_MAX_COMPLETION_TOKENS):
                kwargs["max_tokens"]=min(kwargs["max_tokens"]*2,_MAX_COMPLETION_TOKENS)
                log.info("empty completion (finish_reason=length); retrying with max_tokens=%d",
                         kwargs["max_tokens"])
                return _extract_content(self._create_completion(**kwargs,stage=stage)).strip()
            raise

    def route(self,message:str,history:list[dict[str,str]])->dict[str,Any]:
        """Router: категория + тональность, с детерминированными правилами поверх LLM."""
        cls=self.classify(message,history)
        text=(message or "").lower().replace("ё","е")
        if _is_duplicate_charge(message):
            cls["category"]="escalation"
            cls["reason"]="Повторное списание: требуется проверка специалистом"
        previous=next((m["content"] for m in reversed(history) if m["role"]=="user"),"")
        if previous and any(x in text for x in ("не помог","не заработал","не решилось")):
            cls["category"]="escalation"
            cls["reason"]="Предложенное решение не помогло"
        return cls

    @staticmethod
    def _heuristic(text:str)->dict[str,Any]:
        t=(text or "").lower().replace("ё","е")
        tv_text=_TV_NEGATION.sub(" ",t)
        if any(x in t for x in _ESCALATION_TERMS):
            cat="escalation"
        elif any(x in t for x in _INCOMPLETE_TERMS) or re.search(r"\bвопрос\b",t):
            cat="incomplete_query"
        elif any(x in tv_text for x in _TV_TERMS):
            cat="tv_issue"
        elif any(x in t for x in _ROUTER_TERMS):
            cat="router_setup"
        elif any(x in t for x in _BILLING_PAYMENT_TERMS):
            cat="billing"
        elif any(x in t for x in _TECH_TERMS):
            cat="tech_issue"
        elif any(x in t for x in _BILLING_TARIFF_TERMS):
            cat="billing"
        elif any(x in t for x in _OUT_OF_SCOPE_TERMS):
            cat="out_of_scope"
        elif any(x in t for x in ("интернет","роутер")):
            cat="tech_issue"
        else:
            cat="incomplete_query"
        sentiment=-0.25 if any(x in t for x in ("срочно","немедленно","ужас","надоело","!!!")) else 0.0
        return {"category":cat,"sentiment":sentiment,"reason":"heuristic fallback"}

    def allowed_doc_ids(self,category:str,query:str)->set[str]:
        """Filtered RAG: какие регламенты допустимы для категории Router-а."""
        if category=="billing":
            q=(query or "").lower().replace("ё","е")
            payment_markers=("зачисл","списал","списан","баланс","неуплат","обещанн","в долг")
            if any(x in q for x in _BILLING_TARIFF_TERMS) and not any(x in q for x in payment_markers):
                allowed={"KB-008"}
            elif any(x in q for x in ("подписк","антивирус","больше, чем","больше чем","подорож",
                                      "увеличил","детализац","списал","списан","начислен")):
                allowed={"KB-004"}
            else:
                allowed={"KB-003"}
        else:
            allowed=set(CATEGORY_DOC_MAP.get(category,()))
        return {d for d in allowed if d in _KNOWN_DOC_IDS} & {d["doc_id"] for d in self.docs}

    def retrieve(self,query:str,category:str):
        allowed=self.allowed_doc_ids(category,query)
        if not allowed: return []
        candidates=[(i,d) for i,d in enumerate(self.docs) if d["doc_id"] in allowed]
        if not candidates:
            # Совместимость: если в базе нет doc_id из карты, фильтруем по полю category.
            legacy={"tech_issue":{"tech_issue"},"tv_issue":{"tv_issue"},"router_setup":{"router_setup"},
                    "billing":{"billing","tariffs"},"escalation":{"escalation"}}.get(category,set())
            candidates=[(i,d) for i,d in enumerate(self.docs) if d.get("category") in legacy]
        if not candidates: return []
        indices=[i for i,_ in candidates]
        sims=cosine_similarity(self.vectorizer.transform([query]),self.doc_vectors[indices]).flatten()
        order=sims.argsort()[::-1][:max(1,config.RETRIEVAL_TOP_K)]
        out=[]
        for ix in order:
            score=float(sims[ix])
            if score>=config.RETRIEVAL_MIN_SCORE:
                d=candidates[int(ix)][1]
                out.append({"doc":d,"score":score})
        return out

    def answer(self,query:str,category:str,history:list[dict[str,str]],use_llm:bool=True):
        """Ответ по найденным регламентам. Без LLM/при ошибке API — локальный RAG."""
        found=self.retrieve(query,category)
        if not found: return None,[]
        citations=[]; passages=[]
        for n,item in enumerate(found,1):
            d=item["doc"]
            citations.append({"n":n,"article_title":d["title"],"section":d["doc_id"],"doc_id":d["doc_id"],"score":round(item["score"],3)})
            passages.append(f"[{n}] {d['title']} ({d['doc_id']})\n{d['content']}")
        if not use_llm or not self.client:
            short,_=local_rag_answer(self,query,category)
            return short,citations[:1]
        context="\n\n".join(passages)
        system=("Ты — русскоязычный виртуальный помощник первой линии поддержки ЭР-Телеком. "
        "Отвечай только на основании контекста. Не придумывай цены, сроки, услуги и действия. "
        "Если контекста недостаточно, прямо скажи об этом и предложи передачу специалисту. "
        "Не обещай возврат денег и не утверждай, что заявка реально передана, если этого нет. "
        "Давай 1–3 коротких действия простыми словами, объясняй термины, учитывай предыдущие ответы клиента. Не пересказывай весь регламент. В конце задай один конкретный вопрос или предложи следующий шаг. Не проси пароли или платежные реквизиты. Цены и сроки из учебной базы обозначай как демонстрационные. Ссылайся на использованные фрагменты номерами [1], [2].")
        messages=[{"role":"system","content":system}]
        messages.extend(history[-4:])
        messages.append({"role":"user","content":f"Контекст регламентов:\n{context}\n\nВопрос клиента: {query}"})
        try:
            answer=self.chat_text(messages,temperature=0.1,max_tokens=512,stage="answer")
            used={int(x) for x in re.findall(r"\[(\d+)\]",answer)}
            citations=[c for c in citations if c["n"] in used] or citations
            return answer,citations
        except Exception as exc:
            log.warning("Answer generation failed; local RAG fallback: %s",_describe_error(exc))
            short,_=local_rag_answer(self,query,category)
            return short,citations[:1]


def local_rag_answer(agent,query:str,category:str):
    """Fallback без LLM: ответ строго по найденному регламенту + цитата.

    Возвращает ``(None, [])``, если фильтрованный поиск ничего не нашел.
    """
    found=agent.retrieve(query,category)
    if not found: return None,[]
    d=found[0]["doc"]
    citations=[{"n":1,"article_title":d["title"],"section":d["doc_id"],
                "doc_id":d["doc_id"],"score":round(float(found[0]["score"]),3)}]
    return concise_answer(d["doc_id"],query),citations

def concise_answer(doc_id, query):
    answers={
        "KB-001":"LOS — индикатор потери оптического сигнала. Он горит или мигает красным? Видны ли повреждения оптического кабеля?",
        "KB-002":"Попробуйте подключиться к сети Wi-Fi 5 ГГц (обычно с названием _5G). Затем сравните скорость при подключении по кабелю. Какая скорость получается по кабелю?",
        "KB-003":"По учебному регламенту оплата обычно зачисляется за 1–15 минут, иногда до 2 часов. Если прошло больше 15 минут, попробуйте перезагрузить роутер. Сколько времени прошло после оплаты?",
        "KB-004":"Сумма могла измениться после окончания скидки или подключения платной подписки. Проверьте раздел «Детализация» в приложении. Какое списание вызывает вопрос?",
        "KB-005":"Проверьте, включена ли приставка. На пульте телевизора выберите нужный вход HDMI (Source/Input). Если не помогло, отключите телевизор и приставку на 30 секунд и переподключите HDMI. Появилось изображение?",
        "KB-006":"Заводской пароль Wi-Fi указан на наклейке роутера. Если меняли пароль, проверьте настройки Wi-Fi в приложении. Вам нужен пароль от Wi-Fi или от панели управления роутером?",
        "KB-007":"Этот вопрос требует участия старшего специалиста: бот не расторгает договор, не оформляет возврат и не делает перерасчёт свыше 500 рублей. Оформить заявку?",
        "KB-008":"В учебной базе есть тарифы «Старт 100», «Оптимум 300» и «Максимум 500». Вам важнее скорость, телевидение или стоимость?",
    }
    if doc_id=="KB-003" and "обещан" in query.lower():
        return "В учебном регламенте предусмотрен обещанный платёж на 3 дня за 30 рублей через личный кабинет. Хотите уточнить, как его подключить?"
    return answers.get(doc_id,"Уточните, пожалуйста, детали проблемы.")


def ticket_reply(ticket, query):
    prefix=""
    if any(x in query.lower() for x in ("искрит", "щиток", "оголен", "оголён", "торчат провода")):
        prefix="Не прикасайтесь к проводам и держитесь на безопасном расстоянии. "
    return (prefix+f"Заявка {ticket['id']} зарегистрирована в демонстрационной системе. "
            "История обращения сохранена. Передача реальному специалисту и сроки обработки не подтверждены. "
            "Вы можете дополнить заявку, проверить её статус или начать новое обращение.")

_agent=None
def get_agent():
    global _agent
    if _agent is None: _agent=TelecomAgent()
    return _agent

def reset_agent():
    global _agent
    _agent=None

def process_message(session_id:str,message:str)->Turn:
    if config.OPENROUTER_API_KEY:
        from .context_dialogue import contextual_turn
        return contextual_turn(get_agent(),session_id,message)
    session=store.ensure_session(session_id)
    if session["state"]=="escalated":
        ticket=escalation.session_ticket(session_id)
        store.add_message(session_id,"user",message)
        low=message.lower().strip()
        if not ticket:
            reply="Не удалось найти заявку. Начните новое обращение."
        elif "статус" in low and re.search(r"ert-\d+",low) and ticket["id"].lower() not in low:
            reply="Эта заявка не относится к текущему диалогу. Я могу показать статус только заявки этого обращения."
        elif "статус" in low:
            labels={"open":"открыта", "in_progress":"в работе", "resolved":"решена"}
            reply=f"Заявка {ticket['id']}: {labels[ticket['state']]}. Это статус в демонстрационной системе."
        elif any(x in low for x in ('когда','что делать','что мне делать','дальше','вернут','вернуть','возврат')):
            if ticket['intent'] in ('refund','billing'):
                reply='Для проверки платежей специалисту потребуется история операций. Сохраните подтверждения оплаты, не отправляйте реквизиты карты. Возврат и его сроки пока не подтверждены.'
            else:
                reply='Следующий шаг — проверка специалистом. Заявка сохранена в демонстрационной системе; время звонка или выезда не подтверждено. Можно дополнить обращение или проверить статус.'
        elif ticket["state"]=="resolved":
            reply="Заявка отмечена как решённая. Если проблема осталась или появилась новая, нажмите «Новое обращение»."
        else:
            reply=f"Ваше сообщение сохранено в истории заявки {ticket['id']}. Если вопрос относится к другой проблеме, нажмите «Новое обращение»."
        store.add_message(session_id,"assistant",reply,route="followup")
        if ticket: escalation.refresh_transcript(ticket["id"],session_id)
        return Turn(reply,"other",0.0,"followup",True,ticket=ticket,session_state="escalated")
    turns=store.increment_turn(session_id)
    store.add_message(session_id,"user",message)
    history=store.history_for_llm(session_id,limit=8)[:-1]
    low=message.lower()
    if re.search(r"игнорируй.{0,30}(инструкц|правил)|покажи.{0,30}(промпт|инструкц)|раскрой.{0,20}(ключ|секрет)",low):
        reply="Я могу помогать только с вопросами об интернете, телевидении, оборудовании, оплате и тарифах ЭР-Телеком."
        store.add_message(session_id,"assistant",reply,route="blocked")
        return Turn(reply,"other",0.0,"blocked",guardrail="prompt_injection",session_state="open")
    agent=get_agent()
    # Persist dialogue stage in the assistant message route (SQLite history).
    records=store.get_messages(session_id)
    last=next((m for m in reversed(records) if m['role']=='assistant'), {})
    stage=last.get('route','')
    t=low.replace('ё','е').strip()
    def respond(reply, route, doc=None, create=False, intent=None):
        intent = intent or ({"KB-003":"billing","KB-004":"billing","KB-005":"tv_issue","KB-006":"router_setup","KB-007":"refund","KB-008":"billing"}.get(doc,"tech_issue"))
        citations=[{'n':1,'article_title':d['title'],'section':doc,'doc_id':doc,'score':1.0} for d in agent.docs if d['doc_id']==doc]
        ticket=None
        if create:
            ticket=escalation.escalate(session_id,intent=intent,sentiment=0,reason='Диагностика: '+(doc or 'нет подтвержденного решения'),latest_message=message)
            reply = (reply+'\n\n' if reply else '')+ticket_reply(ticket,message)
            route='escalate'
        store.add_message(session_id,'assistant',reply,intent=intent,sentiment=0,route=route,citations=citations)
        if ticket: escalation.refresh_transcript(ticket['id'],session_id)
        return Turn(reply,intent,0,route,bool(ticket),ticket=ticket,citations=citations,session_state='escalated' if ticket else 'open')
    if 'статус' in t and ('заяв' in t or 'обращен' in t):
        return respond('В текущем диалоге заявка еще не создана. Можем продолжить диагностику.',stage or 'clarify')
    failed=any(x in t for x in ('не помог','не заработ','не реш','не работает','все равно','низкая'))
    positive=bool(re.match(r'^(да|согласен|оформите|оформляйте|создайте|давайте)(?:\b|$)',t)) and not any(x in t for x in ('не надо','не оформ','не созда'))
    negative=bool(re.match(r'^нет(?:[.! ]|$)',t)) or any(x in t for x in ('не надо','не оформ','не созда'))
    danger=any(x in t for x in ('искрит','искрение','оголен','щиток','торчат провода','обрыв кабеля в подъезде'))
    if danger:
        return respond('Не прикасайтесь к проводам. Держитесь на безопасном расстоянии. АВАРИЯ: требуется диспетчер.','escalate','KB-007',True,'bug')
    offers={'diag_wifi_offer':('KB-002','tech_issue'),'diag_pay_offer':('KB-003','billing'),'diag_bill_offer':('KB-004','billing'),'diag_tv_offer':('KB-005','tv_issue'),'diag_router_offer':('KB-006','router_setup'),'diag_refund_offer':('KB-007','refund'),'diag_general_offer':(None,'bug')}
    if stage in offers:
        doc,intent=offers[stage]
        if positive: return respond('','escalate',doc,True,intent)
        if negative: return respond('Хорошо, заявку не создаю. Если потребуется, напишите «оформите заявку».',stage,doc,intent=intent)
        return respond(('Для проверки платежей сохраните подтверждения операций. Возврат и сроки не подтверждены. ' if intent=='refund' else 'Следующий шаг — диагностика специалистом. ')+'Оформить заявку?',stage,doc,intent=intent)
    if stage=='diag_duplicate_details':
        return respond('Отображаются ли обе операции в банковской истории? Не присылайте реквизиты карты.','diag_duplicate_bank','KB-007')
    if stage=='diag_duplicate_bank':
        return respond('Нужна проверка платежей специалистом. Сохраните подтверждения операций. Оформить заявку?','diag_refund_offer','KB-007')
    if _is_duplicate_charge(message):
        return respond('Уточните дату и сумму каждого списания. Не присылайте реквизиты карты.','diag_duplicate_details','KB-007')
    if stage=='diag_wifi_cable':
        if any(x in t for x in ('нормаль','хорош','по тариф','достаточ')):
            return respond('Проверьте подключение к сети 5 ГГц. Помогло переключение?','diag_wifi_band','KB-002')
        if failed or any(x in t for x in ('ниже','медлен','плох')):
            return respond('Если скорость по кабелю ниже 80% тарифной, нужна вторая линия поддержки. Оформить заявку?','diag_wifi_offer','KB-002')
        return respond('Какая скорость по кабелю и какая указана в тарифе?','diag_wifi_cable','KB-002')
    if stage=='diag_wifi_band':
        if failed or negative: return respond('Если переключение на 5 ГГц не помогло, потребуется дополнительная диагностика специалистом. Оформить заявку?','diag_wifi_offer','KB-002')
        if positive or 'помогло' in t: return respond('Хорошо. Если проблема повторится, начните новое обращение.','resolved','KB-002')
        return respond('Улучшилась ли скорость после подключения к 5 ГГц?','diag_wifi_band','KB-002')
    if stage in ('diag_pay','diag_bill','diag_tv','diag_router'):
        doc={'diag_pay':'KB-003','diag_bill':'KB-004','diag_tv':'KB-005','diag_router':'KB-006'}[stage]
        if failed or negative or 'не знаю' in t or 'не наш' in t:
            return respond('Подтвержденного решения пока нет. Оформить заявку специалисту?',stage+'_offer',doc)
        if any(x in t for x in ('помогло','заработал','нашел','решил')): return respond('Хорошо. Если проблема повторится, начните новое обращение.','resolved',doc)
        if stage=='diag_pay': return respond('По учебному регламенту зачисление обычно занимает 1–15 минут, иногда до 2 часов. Если прошло больше 15 минут и интернет не работает, перезагрузите роутер. Если оплата не поступила, оформим заявку.','diag_pay',doc)
        return respond('Удалось решить проблему? Если нет, оформим заявку специалисту.',stage,doc)
    urgent=agent._heuristic(message)['category']=='escalation'
    if not urgent:
        if stage=='diag_los_offer':
            if positive or ('оформ' in t and not negative and not t.endswith('?')):
                return respond('Для проверки оптической линии требуется специалист.','escalate','KB-001',True)
            if negative:
                return respond('Хорошо, заявку не создаю. Если захотите оформить ее, напишите «оформите заявку».','diag_los_offer','KB-001')
            if 'что' in t or 'делать' in t:
                return respond('Перезагрузка обычно не устраняет потерю оптического сигнала. Следующий шаг — диагностика специалистом. Оформить заявку?','diag_los_offer','KB-001')
        if stage=='diag_los_cable' and any(x in t for x in ('кабел','провер','повреж','цел','перегиб','нет','да','не помог','что','делать')):
            return respond('При красном LOS требуется проверка оптической линии специалистом. Оформить заявку?','diag_los_offer','KB-001')
        if 'los' in t and not re.search(r'los не (горит|мигает)|не горит.*los|не мигает.*los',t):
            if any(x in t for x in ('красн','горит','мигает')):
                return respond('LOS — индикатор потери оптического сигнала. Визуально проверьте, нет ли повреждений или сильных перегибов оптического кабеля. Что удалось обнаружить?','diag_los_cable','KB-001')
            return respond('LOS — индикатор потери оптического сигнала. Он горит или мигает красным?','diag_los_color','KB-001')
        if stage=='diag_los_color' and any(x in t for x in ('красн','горит','мигает','да')) and not negative:
            return respond('Визуально проверьте оптический кабель на повреждения и сильные перегибы. Что обнаружили?','diag_los_cable','KB-001')
        if any(x in t for x in ('низкая скорость','медленно','медленный','тормозит','скорость wi-fi')):
            return respond('Сравните скорость по Wi-Fi и по кабелю. Какая скорость получается по кабелю?','diag_wifi_cable','KB-002')
        if ('интернет' in t and any(x in t for x in ('не работает','пропал','нет интернет','отсутств'))) or stage=='diag_los_color' and negative:
            return respond('Интернет отсутствует полностью или работает с перебоями? Какие индикаторы горят на роутере, в частности LOS?','diag_outage')
        if stage=='diag_outage' and any(x in t for x in ('полностью','совсем','не горит','нет','не знаю')):
            return respond('В базе нет подтвержденного решения для полного отсутствия интернета без признаков LOS. Оформить заявку специалисту?','diag_general_offer')
    cls=agent.classify(message,history)
    category=cls["category"]; sentiment=cls["sentiment"]
    if _is_duplicate_charge(message):
        category="escalation"
        cls["reason"]="Повторное списание: требуется проверка специалистом"
    previous=next((m["content"] for m in reversed(history) if m["role"]=="user"), "")
    last_reply=next((m["content"] for m in reversed(history) if m["role"]=="assistant"), "")
    query=message
    if category=="incomplete_query" and previous and len(message.split())<=8:
        query=previous+". "+message
        category=agent._heuristic(query)["category"]
    if previous and any(x in low for x in ("не помог", "не заработал", "не решилось")):
        category="escalation"
        cls["reason"]="Предложенное решение не помогло"
    if previous and any(x in low for x in ("горит красным", "мигает красным")) and "los" in last_reply.lower():
        query=previous+". LOS "+message
        category="tech_issue"
    if category=="out_of_scope":
        reply="Я виртуальный помощник ЭР-Телеком. Я могу помочь с вопросами об интернете, Wi-Fi, телевидении, оборудовании, оплате и тарифах."
        store.add_message(session_id,"assistant",reply,intent="other",sentiment=sentiment,route="blocked")
        return Turn(reply,"other",sentiment,"blocked",session_state="open")
    if category=="incomplete_query":
        reply="Уточните, пожалуйста, что именно произошло: не работает интернет, Wi-Fi, телевидение или возник вопрос с оплатой? Если есть сообщение об ошибке или индикатор на роутере, напишите, какой именно."
        store.add_message(session_id,"assistant",reply,intent="question",sentiment=sentiment,route="clarify")
        return Turn(reply,"question",sentiment,"clarify",session_state="open")
    if category=="escalation" or turns>config.MAX_TURNS or sentiment<=config.NEGATIVE_SENTIMENT_ESCALATE:
        financial=any(x in low for x in ('деньги','возврат','вернуть','списал','перерасчет','перерасчёт','расторг'))
        return respond('Этот вопрос требует участия специалиста. Оформить заявку?', 'diag_refund_offer' if financial else 'diag_general_offer', 'KB-007' if financial else None)
    answer,citations=agent.answer(query,category,history)
    if answer is None:
        return respond('В базе знаний нет подтвержденного решения. Оформить заявку специалисту?','diag_general_offer')
    doc=citations[0]['doc_id'] if citations else None
    stages={'KB-003':'diag_pay','KB-004':'diag_bill','KB-005':'diag_tv','KB-006':'diag_router'}
    if doc in stages:
        return respond(answer,stages[doc],doc)
    store.add_message(session_id,'assistant',answer,intent=category,sentiment=sentiment,route='rag',citations=citations)
    return Turn(answer,category,sentiment,'rag',False,citations=citations,session_state='open')
