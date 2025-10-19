import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.rag.ingest import build_authority_index

if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(base, ".."))
    data_dir = os.path.join(root, "data", "authorities")
    out_dir = os.path.join(root, "data", "authorities")
    os.makedirs(out_dir, exist_ok=True)
    idx_path = build_authority_index(data_dir, out_dir)
    print(f"Built authority index: {idx_path}")
