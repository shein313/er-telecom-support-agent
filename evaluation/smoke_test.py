"""Offline smoke test for the integrated ER-Telecom Router + Filtered RAG."""
import json
from pathlib import Path
from src.telecom_pipeline import TelecomAgent, CATEGORY_DOC_MAP

ROOT = Path(__file__).resolve().parents[1]
agent = TelecomAgent()
rows = json.loads((ROOT / "data" / "test_dataset.json").read_text(encoding="utf-8"))
expected_top_doc = {
    "001": "KB-001", "002": "KB-002", "003": "KB-003", "006": "KB-005",
    "007": "KB-006", "008": "KB-004", "011": "KB-001", "012": "KB-002",
    "013": "KB-003", "014": "KB-008", "015": "KB-008", "016": "KB-006",
    "017": "KB-005", "022": "KB-008", "023": "KB-002", "026": "KB-001",
    "027": "KB-004", "028": "KB-006",
}

# Обязательные случаи Router-а (включая отрицание «без телевидения»).
extra_category_cases = [
    ("На роутере горит красный индикатор LOS", "tech_issue"),
    ("Как поменять пароль Wi-Fi?", "router_setup"),
    ("Не работает телевизор", "tv_issue"),
    ("Мне дважды списали деньги за интернет", "billing"),
    ("Хочу поговорить с оператором", "escalation"),
    ("Посоветуйте самый дешёвый тариф без телевидения", "billing"),
]

# Filtered RAG: категория -> регламент, который обязан находиться поиском.
category_doc_cases = [
    ("На терминале горит красный LOS", "tech_issue", "KB-001"),
    ("Как поменять пароль от Wi-Fi", "router_setup", "KB-006"),
    ("Приставка пишет нет сигнала", "tv_issue", "KB-005"),
    ("Сколько стоит самый дешёвый тариф", "billing", "KB-008"),
    ("Почему списалось больше, чем обычно", "billing", "KB-004"),
    ("Я оплатил через СБП, деньги не пришли", "billing", "KB-003"),
    ("Хочу расторгнуть договор", "escalation", "KB-007"),
]

category_errors = []
retrieval_errors = []
for row in rows:
    predicted = agent._heuristic(row["query"])["category"]
    if predicted != row["category"]:
        category_errors.append((row["id"], row["category"], predicted))
    expected = expected_top_doc.get(row["id"])
    if expected:
        results = agent.retrieve(row["query"], predicted)
        actual = results[0]["doc"]["doc_id"] if results else None
        if actual != expected:
            retrieval_errors.append((row["id"], expected, actual))

for text, expected in extra_category_cases:
    predicted = agent._heuristic(text)["category"]
    if predicted != expected:
        category_errors.append((text, expected, predicted))

for query, category, expected in category_doc_cases:
    results = agent.retrieve(query, category)
    actual = results[0]["doc"]["doc_id"] if results else None
    if actual != expected:
        retrieval_errors.append((query, expected, actual))

for category in ("tech_issue", "router_setup", "tv_issue", "billing", "escalation"):
    if not CATEGORY_DOC_MAP.get(category):
        category_errors.append((category, "non-empty CATEGORY_DOC_MAP", "empty"))
    else:
        # Поиск не должен возвращать документы вне разрешенного набора.
        sample = {
            "tech_issue": "горит красный LOS",
            "router_setup": "как поменять пароль Wi-Fi",
            "tv_issue": "нет сигнала на приставке",
            "billing": "сколько стоит тариф",
            "escalation": "хочу расторгнуть договор",
        }[category]
        extra = {r["doc"]["doc_id"] for r in agent.retrieve(sample, category)} - set(CATEGORY_DOC_MAP[category])
        if extra:
            retrieval_errors.append((category, "only mapped docs", sorted(extra)))

total_categories = len(rows) + len(extra_category_cases)
total_retrieval = len(expected_top_doc) + len(category_doc_cases)
print(f"Категории: {total_categories-len(category_errors)}/{total_categories}")
print(f"Поиск правильного основного регламента: {total_retrieval-len(retrieval_errors)}/{total_retrieval}")
if category_errors:
    print("Ошибки категорий:", category_errors)
if retrieval_errors:
    print("Ошибки поиска:", retrieval_errors)
if category_errors or retrieval_errors:
    raise SystemExit(1)
print("SMOKE TEST: PASS")
