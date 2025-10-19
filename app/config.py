import os
from dotenv import load_dotenv
load_dotenv()

LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOPK_PER_TOPIC = int(os.getenv("TOPK_PER_TOPIC", "6"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1200"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
AUTHORITIES_DIR = os.path.join(DATA_DIR, "authorities")
CASES_DIR = os.path.join(DATA_DIR, "cases")
