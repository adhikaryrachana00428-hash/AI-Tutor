import json
import os
import tempfile
import uuid
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config as C, ingest, llm, rag

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = rag.load_images()
cache = {}

@app.exception_handler(httpx.HTTPError)
def model_down(request, exc):
    return JSONResponse({"detail": "Model service unavailable. Is Ollama running?"}, 503)

def load(topic_id):
    if not topic_id.isalnum():  # blocks path traversal
        raise HTTPException(400, "Invalid topicId")
    d = os.path.join("data", topic_id)
    if not os.path.exists(os.path.join(d, "vectors.npy")):
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    with open(os.path.join(d, "chunks.json")) as f:
        return json.load(f), np.load(os.path.join(d, "vectors.npy"))

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    data = file.file.read(C.MAX_PDF_MB * 1024 * 1024 + 1)
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, "PDF is too large")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "in.pdf")
        with open(path, "wb") as f:
            f.write(data)
        try:
            pages = ingest.extract_pages(path)
        except ValueError as e:
            raise HTTPException(422, str(e))
    chunks = ingest.chunk_pages(pages)
    vectors = llm.embed([c["text"] for c in chunks])
    topic_id = uuid.uuid4().hex[:12]
    d = os.path.join("data", topic_id)
    os.makedirs(d)
    with open(os.path.join(d, "chunks.json"), "w") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}

class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors = load(body.topicId)
    question = body.question.strip()
    if len(question) < 2:
        raise HTTPException(422, "Empty question")
    result = rag.answer(question, chunks, vectors)
    if "img" not in cache:
        cache["img"] = rag.image_vectors(IMAGES)
    return {"answer": result["answer"], "sources": result["sources"],
            "image": rag.pick_image(question, result, IMAGES, cache["img"]),
            "debug": {"top_score": round(result["top_score"], 3)}}

@app.get("/images/{topic_id}")
def images(topic_id: str):
    load(topic_id)
    return [{**i, "url": "/static/images/" + i["filename"]} for i in IMAGES]
