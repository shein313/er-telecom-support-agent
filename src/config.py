"""Central configuration, read once from the environment.

Every value has a safe default so the package imports without a `.env` file.
LLM calls use the OpenRouter-compatible API when OPENROUTER_API_KEY is configured.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (the directory that contains this package).
ROOT = Path(__file__).resolve().parent.parent

# Load a local .env if python-dotenv is installed. It is a hard dependency in
# requirements.txt, but we guard the import so the module never fails to load.
# Путь к .env задаётся явно: без него python-dotenv ищет файл от текущего
# каталога процесса, и при запуске uvicorn из другого каталога ключ молча не
# загружался, а приложение переходило в режим без LLM.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}

# --- OpenRouter (OpenAI-compatible) -----------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
# Модель проекта. Значение из окружения (.env) имеет приоритет и не меняется.
# По умолчанию — бесплатный маршрутизатор OpenRouter, чтобы приложение не
# уходило на платную модель, если .env отсутствует.
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()
# Таймаут одного запроса к OpenRouter, секунды (используется в pipeline).
OPENROUTER_TIMEOUT = float(os.getenv("OPENROUTER_TIMEOUT", "35"))
# Сколько раз повторять запрос при временных ошибках (429/5xx/таймаут).
# 401/402/403/404/400/422 не повторяются: это ключ, баланс или конфигурация.
OPENROUTER_MAX_RETRIES = int(os.getenv("OPENROUTER_MAX_RETRIES", "1"))
# Базовая пауза перед повтором, секунды (растёт экспоненциально, но не более 5 с).
OPENROUTER_RETRY_BACKOFF = float(os.getenv("OPENROUTER_RETRY_BACKOFF", "0.8"))
# Жёсткий бюджет попыток LLM на один ход диалога. Ограничивает каскад
# «Router + ответ + повторы» и не даёт одному сообщению занять минуты.
MAX_LLM_CALLS_PER_TURN = int(os.getenv("MAX_LLM_CALLS_PER_TURN", "3"))
NIM_EMBED_MODEL = "not-used"

# --- Storage paths -----------------------------------------------------------
KB_DIR = Path(os.getenv("KB_DIR", str(ROOT / "kb")))
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
INDEX_PATH = Path(os.getenv("INDEX_PATH", str(DATA_DIR / "kb_index.npz")))
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "support_agent.db")))

# --- Behaviour ---------------------------------------------------------------
# The human-handoff webhook. Left blank by default; escalation still records the
# ticket in SQLite and simply marks the webhook as "not configured".
SUPPORT_WEBHOOK_URL = os.getenv("SUPPORT_WEBHOOK_URL", "").strip()

# After this many user turns in one session, escalate to a human regardless of
# intent. The router deliberately errs toward escalation.
MAX_TURNS = int(os.getenv("MAX_TURNS", "8"))

# How many KB chunks to retrieve per question.
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "2"))

# Cosine-similarity floor below which a retrieved chunk is considered irrelevant.
RETRIEVAL_MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.025"))

# Минимальная релевантность найденного регламента, при которой типовой сценарий
# обслуживается локально (без обращения к OpenRouter). Если лучший найденный
# документ слабее порога, вопрос считается нестандартным и уходит в LLM.
LOCAL_ANSWER_MIN_SCORE = float(os.getenv("LOCAL_ANSWER_MIN_SCORE", "0.06"))

# Сколько последних реплик диалога и символов в каждой отправлять в модель.
# Полная история в каждом запросе раздувает промпт и замедляет ответ.
LLM_HISTORY_MESSAGES = int(os.getenv("LLM_HISTORY_MESSAGES", "6"))
LLM_HISTORY_MAX_CHARS = int(os.getenv("LLM_HISTORY_MAX_CHARS", "280"))

# Sentiment at or below this value (range -1..1) forces escalation even for a
# plain question.
NEGATIVE_SENTIMENT_ESCALATE = float(os.getenv("NEGATIVE_SENTIMENT_ESCALATE", "-0.7"))

# CORS: comma-separated list of allowed origins for the widget, or "*".
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")

# Run an extra LLM "judge" pass on outbound answers to catch subtle promises the
# regex misses. Costs one extra call per answer; on by default, disable for speed.
JUDGE_OUTPUT = _as_bool(os.getenv("JUDGE_OUTPUT", "true"))

# --- Product identity (the fictional product this agent supports) ------------
PRODUCT_NAME = "ЭР-Телеком"
COMPANY_NAME = "ЭР-Телеком"
SUPPORT_EMAIL = ""
DOCS_URL = ""


def data_dir() -> Path:
    """Return the data directory, creating it if necessary."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
