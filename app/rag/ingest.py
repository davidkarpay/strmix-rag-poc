import os, json
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
from .index import chunk_text, embed_texts, save_index, load_index, SimpleIndex, stable_id, now_id

def extract_pdf_text(pdf_path: str):
    doc = fitz.open(pdf_path)
    all_chunks = []
    for i, page in enumerate(doc):
        text = page.get_text("text") or ""
        chunks = chunk_text(text, page=i+1, step=1000, overlap=200)
        all_chunks.extend(chunks)
    return all_chunks

def build_index_for_pdf(pdf_path: str, out_dir: str, emb_model_name: str):
    os.makedirs(out_dir, exist_ok=True)
    chunks = extract_pdf_text(pdf_path)
    texts = [c["text"] for c in chunks]
    metas = [c["meta"] for c in chunks]
    ids = [stable_id(f"{os.path.basename(pdf_path)}::{m.get('page','?')}::{t[:40]}") for t, m in zip(texts, metas)]

    emb_model = SentenceTransformer(emb_model_name)
    vecs = emb_model.encode(texts, normalize_embeddings=True).astype("float32")
    dim = vecs.shape[1]

    idx_file = os.path.join(out_dir, os.path.splitext(os.path.basename(pdf_path))[0] + ".npz")
    save_index(idx_file, vecs, metas, ids, dim)

    meta_file = idx_file + ".meta.json"
    with open(meta_file, "w") as f:
        json.dump({"pdf": os.path.basename(pdf_path), "ids": ids, "metas": metas, "texts": texts}, f)

    return idx_file, meta_file

def build_authority_index(authority_dir: str, out_dir: str, emb_model_name: str="sentence-transformers/all-MiniLM-L6-v2"):
    pdfs = [os.path.join(authority_dir, p) for p in os.listdir(authority_dir) if p.lower().endswith(".pdf")]
    if not pdfs:
        raise RuntimeError(f"No PDFs found in {authority_dir}. Place NIST/SWGDAM PDFs there first.")
    all_vecs, all_meta, all_ids, all_texts = [], [], [], []

    emb_model = SentenceTransformer(emb_model_name)
    for pdf in pdfs:
        chunks = extract_pdf_text(pdf)
        texts = [c["text"] for c in chunks]
        metas = [{"page": c["meta"]["page"], "doc": os.path.basename(pdf)} for c in chunks]
        ids = [stable_id(f"{os.path.basename(pdf)}::{m.get('page','?')}::{t[:40]}") for t, m in zip(texts, metas)]
        vecs = emb_model.encode(texts, normalize_embeddings=True).astype("float32")

        all_vecs.append(vecs); all_meta += metas; all_ids += ids; all_texts += texts

    all_vecs = np.vstack(all_vecs)
    dim = all_vecs.shape[1]
    idx_file = os.path.join(out_dir, "authorities.npz")
    save_index(idx_file, all_vecs, all_meta, all_ids, dim)

    meta_file = idx_file + ".meta.json"
    with open(meta_file, "w") as f:
        json.dump({"ids": all_ids, "metas": all_meta, "texts": all_texts}, f)

    return idx_file
