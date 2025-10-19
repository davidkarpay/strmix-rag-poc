# STRmix-RAG-POC (LM Studio, Mac M1 friendly)

A minimal Retrieval-Augmented Generation (RAG) proof-of-concept to **critique STRmix DNA reports** locally
using **LM Studio's OpenAI-compatible API**. Designed for a MacBook Air M1 with limited RAM.

> ✅ Tested startup flow: LM Studio (Dev Server ON) + tiny model **liquid/lfm2-1.2b** as a first pass.

---

## 0) Prereqs

1. **LM Studio** installed → Open **Developer** tab → toggle **"Start Server"**.
   - Default: `http://localhost:1234/v1` (OpenAI-compatible).
   - Load a small instruct model, e.g. **liquid/lfm2-1.2b** for POC (or any 7B Q4_K_M later).
2. **Python 3.10+** on macOS.
3. **Poppler** not required. We use **PyMuPDF** (works for digital PDFs). For **scanned PDFs** you’ll also need:
   - `brew install tesseract` and `pip install pytesseract Pillow` (optional).

> If `faiss-cpu` fails to install on your Mac, the app automatically falls back to a pure NumPy cosine search.

---

## 1) Quickstart

```bash
cd strmix-rag-poc
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.sample .env   # edit if you changed LM Studio port/URL

# (A) Add authorities (PDFs) into ./data/authorities/
# Suggested: NISTIR 8503, NISTIR 8351 + Supplement, SWGDAM PGS/LR/Validation PDFs

# Build authority index
python scripts/build_authorities.py

# Run the API
uvicorn app.main:app --reload --port 8000
```

Now open: `http://127.0.0.1:8000/docs`

- **POST** `/ingest/case` → upload your STRmix case PDF.
- **POST** `/analyze` → run the checklist critique (dual-index retrieval → LM Studio chat).

---

## 2) Endpoints

### `POST /ingest/case`
Upload a case report PDF; the server extracts text, chunks, embeds, and builds a case index.

### `POST /analyze`
Body example:
```json
{
  "case_id": "latest",
  "k": 6,
  "topics": ["input_quality","validation_scope","model_fit","sensitivity","reporting","human_factors","reproducibility"]
}
```
Returns structured JSON with: `topic`, `finding`, `why`, `support_quote`, `citations`, `risk_flag`.

### `POST /ingest/authorities` (optional convenience)
If you’ve placed PDFs under `./data/authorities/`, this endpoint builds/refreshes the authority index.

---

## 3) Files & Folders

- `app/` — FastAPI app and RAG modules
- `data/authorities/` — put your NIST/SWGDAM/PCAST PDFs here
- `data/cases/` — uploaded case PDFs and derived indices
- `scripts/` — helper scripts (build authority index, etc.)

---

## 4) Troubleshooting

- **FAISS install trouble**: the app catches ImportError and switches to NumPy cosine search.
- **SentenceTransformer download slow**: models are cached under `~/.cache/` (default). You can set `HF_HOME` if needed.
- **LM Studio connection**: ensure Dev Server shows “Server running…” and a model is loaded. Update `.env` if you changed port.

---

## 5) Notes

This POC uses a **tight checklist prompt** to keep small models grounded. For better reasoning, switch to a 7B (Q4) model later.
**Always verify outputs**. This tool surfaces candidate issues and citations; it is not legal advice or scientific proof.

