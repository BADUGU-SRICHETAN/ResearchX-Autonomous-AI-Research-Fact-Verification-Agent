import os
from pathlib import Path

from dotenv import load_dotenv


# ==================================================
# PROJECT DIRECTORIES
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

BACKEND_DIR = PROJECT_ROOT / "backend"

DATA_DIR = PROJECT_ROOT / "data"
RESEARCH_DATA_DIR = DATA_DIR / "research"
DOCUMENTS_DIR = DATA_DIR / "documents"

REPORTS_DIR = PROJECT_ROOT / "reports"


# ==================================================
# CREATE REQUIRED DIRECTORIES
# ==================================================

for directory in [
    DATA_DIR,
    RESEARCH_DATA_DIR,
    DOCUMENTS_DIR,
    REPORTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

APP_NAME = os.getenv("APP_NAME", "ResearchX")

API_HOST = os.getenv("API_HOST", "127.0.0.1")

API_PORT = int(os.getenv("API_PORT", "8000"))


# ==================================================
# LLM PROVIDER CONFIGURATION
# ==================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "gemini",
).strip().lower()

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    "",
).strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite",
).strip()

GEMINI_TIMEOUT = int(
    os.getenv("GEMINI_TIMEOUT", "180")
)


# ==================================================
# OLLAMA CONFIGURATION
# ==================================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
).rstrip("/")

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:3b"
)

OLLAMA_TIMEOUT = int(
    os.getenv("OLLAMA_TIMEOUT", "180")
)


# ==================================================
# RESEARCH CONFIGURATION
# ==================================================

MAX_SEARCH_RESULTS = int(
    os.getenv("MAX_SEARCH_RESULTS", "5")
)

MAX_PAGE_CHARS = int(
    os.getenv("MAX_PAGE_CHARS", "10000")
)

# Maximum downloaded webpage response size (2 MB).
MAX_PAGE_BYTES = int(
    os.getenv("MAX_PAGE_BYTES", str(2 * 1024 * 1024))
)

# ==================================================
# LOGGING CONFIGURATION
# ==================================================

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
).strip().upper()


# ==================================================
# API RATE LIMIT CONFIGURATION
# ==================================================

RESEARCH_RATE_LIMIT = int(
    os.getenv("RESEARCH_RATE_LIMIT", "5")
)

RESEARCH_RATE_WINDOW_SECONDS = int(
    os.getenv("RESEARCH_RATE_WINDOW_SECONDS", "60")
)


# ==================================================
# RESEARCH WORKFLOW TIMEOUT
# ==================================================

RESEARCH_WORKFLOW_TIMEOUT_SECONDS = int(
    os.getenv("RESEARCH_WORKFLOW_TIMEOUT_SECONDS", "600")
)

if RESEARCH_WORKFLOW_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "RESEARCH_WORKFLOW_TIMEOUT_SECONDS must be positive."
    )
