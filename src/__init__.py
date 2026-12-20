"""support-agent-stack: a complete customer-support AI agent service.

Modules
-------
config      Environment-driven settings.
llm         Thin NVIDIA NIM (OpenAI-compatible) client for chat and embeddings.
db          SQLite connection helper and schema.
store       Session and message persistence.
rag         Knowledge-base index build and cited retrieval.
guardrails  Input and output safety checks.
escalation  Ticket creation, priority scoring and the human-handoff webhook.
pipeline    The per-message processing pipeline that ties it all together.
api         FastAPI application exposing chat, admin and the widget.
"""

__version__ = "0.1.0"
