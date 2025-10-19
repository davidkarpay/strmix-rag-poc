# app/main.py

import os
import json
import time
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from openai import OpenAI

from .config import (
    LMSTUDIO_BASE_URL,
    LMSTUDIO_API_KEY,
    EMBEDDING_MODEL,
    TOPK_PER_TOPIC,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
    AUTHORITIES_DIR,
    CASES_DIR,
)
from .rag.ingest import build_index_for_pdf, build_authority_index
from .rag.index import load_index
from .rag.retrieve import topk
from .rag.prompts import SYSTEM_PROMPT, CHECKLIST_TOPICS, TOPIC_SEEDS, build_user_prompt


app = FastAPI(title="STRmix-RAG-POC", version="0.1.0")


def _load_meta(meta_path: str) -> Dict[str, Any]:
    with open(meta_path, "r") as f:
        return json.load(f)


def load_authorities():
    idx_path = os.path.join(AUTHORITIES_DIR, "authorities.npz")
    meta_path = idx_path + ".meta.json"
    if not os.path.exists(idx_path) or not os.path.exists(meta_path):
        raise RuntimeError("Authority index not found. Run /ingest/authorities or the build script first.")
    idx, metas, ids = load_index(idx_path)
    meta = _load_meta(meta_path)
    texts = meta["texts"]
    return idx, metas, ids, texts


def load_latest_case():
    files = [f for f in os.listdir(CASES_DIR) if f.endswith(".npz")]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(CASES_DIR, f)), reverse=True)
    idx_path = os.path.join(CASES_DIR, files[0])
    meta_path = idx_path + ".meta.json"
    idx, metas, ids = load_index(idx_path)
    meta = _load_meta(meta_path)
    texts = meta["texts"]
    return idx_path, idx, metas, ids, texts


class AnalyzeBody(BaseModel):
    case_id: Optional[str] = "latest"
    k: int = TOPK_PER_TOPIC
    topics: Optional[List[str]] = None
    strict: bool = True  # validate quotes + citations


def _validate_findings(
    findings: Any,
    case_snips: List[Dict[str, Any]],
    auth_snips: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Enforce:
      - at least one 'case' and one 'authority' citation per finding
      - support_quote must appear in one of the provided snippets
    """
    c_map = {s["chunk_id"]: s["text"] for s in case_snips}
    a_map = {s["chunk_id"]: s["text"] for s in auth_snips}
    bucket_texts = list(c_map.values()) + list(a_map.values())

    def contains_quote(quote: str) -> bool:
        if not quote or len(quote.strip()) < 8:
            return False
        qq = quote.strip()
        for t in bucket_texts:
            if qq in t:
                return True
        return False

    out: List[Dict[str, Any]] = []
    if not isinstance(findings, list):
        return out

    for f in findings:
        f = dict(f)
        citations = f.get("citations", []) or []
        has_case = any((c.get("type") == "case") for c in citations)
        has_auth = any((c.get("type") == "authority") for c in citations)
        quote_ok = contains_quote(f.get("support_quote", ""))

        if not (has_case and has_auth and quote_ok):
            f["risk_flag"] = "HIGH"
            f["validation"] = {
                "has_case_citation": has_case,
                "has_authority_citation": has_auth,
                "quote_matches_context": quote_ok,
                "status": "UNSUPPORTED—needs expert review",
            }
        out.append(f)
    return out


@app.post("/ingest/case")
async def ingest_case(file: UploadFile = File(...)):
    os.makedirs(CASES_DIR, exist_ok=True)
    dest_pdf = os.path.join(CASES_DIR, f"{int(time.time())}_{file.filename}")
    with open(dest_pdf, "wb") as f:
        f.write(await file.read())
    idx_path, meta_path = build_index_for_pdf(dest_pdf, CASES_DIR, EMBEDDING_MODEL)
    return {"ok": True, "case_index": os.path.basename(idx_path)}


@app.post("/ingest/authorities")
def ingest_authorities():
    idx_path = build_authority_index(AUTHORITIES_DIR, AUTHORITIES_DIR, EMBEDDING_MODEL)
    return {"ok": True, "authority_index": os.path.basename(idx_path)}


@app.get("/debug/retrieval")
def debug_retrieval(k: int = 4, topic: Optional[str] = None):
    try:
        a_idx, a_metas, a_ids, a_texts = load_authorities()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    case_loaded = load_latest_case()
    if not case_loaded:
        raise HTTPException(status_code=400, detail="No case index found. Upload a case via /ingest/case first.")
    c_idx_path, c_idx, c_metas, c_ids, c_texts = case_loaded

    from sentence_transformers import SentenceTransformer
    emb_model = SentenceTransformer(EMBEDDING_MODEL)

    topics = [topic] if topic else CHECKLIST_TOPICS
    out: Dict[str, Any] = {}
    for t in topics:
        seeds = TOPIC_SEEDS.get(t, [t])
        case_snips = topk(c_idx, emb_model, seeds, k=k, all_texts=c_texts, all_meta=c_metas, all_ids=c_ids)
        auth_snips = topk(a_idx, emb_model, seeds, k=k, all_texts=a_texts, all_meta=a_metas, all_ids=a_ids)
        out[t] = {"case": case_snips, "authority": auth_snips}
    return out


@app.post("/analyze")
def analyze(body: AnalyzeBody):
    # Load authorities & case
    a_idx, a_metas, a_ids, a_texts = load_authorities()
    case_loaded = load_latest_case()
    if not case_loaded:
        return {"ok": False, "error": "No case index found. Upload a case PDF via /ingest/case first."}
    c_idx_path, c_idx, c_metas, c_ids, c_texts = case_loaded

    # Embedding model for retrieval
    from sentence_transformers import SentenceTransformer
    emb_model = SentenceTransformer(EMBEDDING_MODEL)

    topics = body.topics or CHECKLIST_TOPICS
    k = body.k

    # Retrieval (dual index)
    case_snips_all: List[Dict[str, Any]] = []
    auth_snips_all: List[Dict[str, Any]] = []
    for t in topics:
        seeds = TOPIC_SEEDS.get(t, [t])
        case_snips = topk(c_idx, emb_model, seeds, k=k, all_texts=c_texts, all_meta=c_metas, all_ids=c_ids)
        auth_snips = topk(a_idx, emb_model, seeds, k=k, all_texts=a_texts, all_meta=a_metas, all_ids=a_ids)
        case_snips_all.extend(case_snips)
        auth_snips_all.extend(auth_snips)

    # Compose prompt
    user_prompt = build_user_prompt(case_snips_all, auth_snips_all)

    # Some LM Studio prompt templates don't allow "system" role.
    # We inline the system instructions into the single user message.
    user_content = f"""[SYSTEM INSTRUCTIONS]
{SYSTEM_PROMPT}

[USER REQUEST]
{user_prompt}
"""

    client = OpenAI(base_url=LMSTUDIO_BASE_URL, api_key=LMSTUDIO_API_KEY)
    resp = client.chat.completions.create(
        model="local-model",  # LM Studio will use the currently loaded model
        messages=[
            {"role": "user", "content": user_content},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    content = resp.choices[0].message.content

    # Parse and (optionally) validate
    try:
        parsed = json.loads(content)
    except Exception:
        return {"ok": True, "raw": content, "note": "Model did not return JSON."}

    if body.strict:
        parsed = _validate_findings(parsed, case_snips_all, auth_snips_all)

    return {
        "ok": True,
        "result": parsed,
        "context_used": {
            "case_chunks": [s["chunk_id"] for s in case_snips_all],
            "authority_chunks": [s["chunk_id"] for s in auth_snips_all],
        },
    }