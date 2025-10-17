import os
import re
import pickle
import fitz  # PyMuPDF
import numpy as np
import faiss
from PyPDF2 import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer

# ===== Configuration =====
EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_TOKENS_PER_CHUNK = 200  # You can adjust based on use case
CHUNK_OVERLAP = 30
INDEX_FILE = "vector_index.pkl"

# ===== Load Model =====
model = SentenceTransformer(EMBED_MODEL)

# ===== File Text Extraction =====
def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

    elif ext == ".pdf":
        # Try PyMuPDF first for better text layout
        try:
            doc = fitz.open(file_path)
            for page in doc:
                text += page.get_text("text") or ""
        except Exception:
            # Fallback to PyPDF2 if needed
            reader = PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() or ""

    elif ext == ".docx":
        doc = Document(file_path)
        for para in doc.paragraphs:
            text += para.text + "\n"

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return text.strip()

# ===== Chunking Utilities =====
_heading_pat = re.compile(r'(^\s*\d+(\.\d+)*\s+[A-Z].+|^[A-Z][A-Z\s]{3,}$)')

def split_chunk(text, max_tokens=MAX_TOKENS_PER_CHUNK, overlap=CHUNK_OVERLAP):
    words = text.split()
    if len(words) <= max_tokens:
        return [text]

    parts, start = [], 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        parts.append(" ".join(words[start:end]))
        if end == len(words): 
            break
        start = end - overlap
    return parts

def smart_chunk_text(text):
    blocks = text.split("\n\n")  # Separate paragraphs roughly
    current = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if _heading_pat.match(block) and current:
            yield from split_chunk(" ".join(current))
            current = [block]
        else:
            current.append(block)
    if current:
        yield from split_chunk(" ".join(current))

# ===== Build FAISS Index =====
def build_index_from_file(file_path, save_to_disk=True):
    print(f"[INFO] Extracting text from {file_path}...")
    text = extract_text(file_path)

    print("[INFO] Chunking text...")
    chunks = list(smart_chunk_text(text))

    print(f"[INFO] Creating embeddings for {len(chunks)} chunks...")
    embeds = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    embeds = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)

    dim = embeds.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeds.astype("float32"))

    if save_to_disk:
        print(f"[INFO] Saving index to {INDEX_FILE}")
        with open(INDEX_FILE, "wb") as f:
            pickle.dump({"chunks": chunks, "embeddings": embeds}, f)

    print("[INFO] Index built successfully ✅")
    return index, chunks
