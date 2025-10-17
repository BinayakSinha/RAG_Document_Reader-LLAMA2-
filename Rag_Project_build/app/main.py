
from fastapi import FastAPI, UploadFile, File
from .ingest import build_index_from_file
from .search import retrieve
from .llm import synthesize_answer_llama2

app = FastAPI(title="Knowledge-Base RAG (LLaMA 2)")

INDEX = None
CHUNKS = None

@app.post("/ingest/")
async def ingest_pdf(file: UploadFile = File(...)):
    path = f"/tmp/{file.filename}"
    with open(path, "wb") as f:
        f.write(await file.read())
    global INDEX, CHUNKS
    INDEX, CHUNKS = build_index_from_file(path)
    return {"status": "ok", "chunks_indexed": len(CHUNKS)}

@app.post("/query/")
async def query(q: dict):
    question = q.get("question")
    if INDEX is None:
        return {"error": "No index found. Please upload documents first."}
    results = retrieve(question, INDEX, CHUNKS)
    answer = synthesize_answer_llama2(question, results)
    return {"answer": answer, "retrieved": results}

