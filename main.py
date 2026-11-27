import time
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import (
    extract_video_id,
    build_video_index,
    retrieve_relevant_chunks,
    generate_answer,
    load_embeddings,
    load_reranker,
    load_groq,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once at startup so the first user request isn't slow
    t = time.time()
    load_embeddings()
    load_reranker()
    load_groq()
    print(f"Models warmed up in {time.time() - t:.1f}s")
    yield


app = FastAPI(title="YouTube RAG Assistant", lifespan=lifespan)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ---- Per-video cache (5 most recent videos; shared across users) ----
MAX_CACHED_VIDEOS = 5
_video_cache = OrderedDict()
_cache_lock = threading.Lock()
_build_locks = {}


def get_index(video_id):
    with _cache_lock:
        if video_id in _video_cache:
            _video_cache.move_to_end(video_id)
            return _video_cache[video_id]
        build_lock = _build_locks.setdefault(video_id, threading.Lock())

    # Only one request builds a given video; others wait and reuse the result
    with build_lock:
        with _cache_lock:
            if video_id in _video_cache:
                _video_cache.move_to_end(video_id)
                return _video_cache[video_id]

             try:
            t = time.time()
            index = build_video_index(video_id)
            print(f"[timing] built index for {video_id}: {time.time() - t:.1f}s")

            with _cache_lock:
                _video_cache[video_id] = index
                _video_cache.move_to_end(video_id)
                while len(_video_cache) > MAX_CACHED_VIDEOS:
                    _video_cache.popitem(last=False)
        finally:
            with _cache_lock:
                _build_locks.pop(video_id, None)

        return index


class VideoRequest(BaseModel):
    video_url: str


class QuestionRequest(BaseModel):
    url: str
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    with open("templates/index.html", "r", encoding="utf-8") as file:
        return file.read()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/load")
def load_video(request: VideoRequest):
    video_id = extract_video_id(request.video_url)

    if not video_id:
        return {"error": "Invalid YouTube URL."}

    try:
        get_index(video_id)
        return {"message": "Video loaded successfully."}

    except Exception as e:
        return {"error": str(e)}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        video_id = extract_video_id(request.url)
        question = request.question

        if not video_id:
            return {"error": "Invalid YouTube URL"}

        video_index = get_index(video_id)

        t0 = time.time()
        ranked_documents = retrieve_relevant_chunks(question, video_index)
        t1 = time.time()

        answer = generate_answer(question, ranked_documents)
        t2 = time.time()

        print(
            f"[timing] retrieve+rerank: {t1 - t0:.1f}s | "
            f"groq: {t2 - t1:.1f}s | total: {t2 - t0:.1f}s"
        )

        return {"answer": answer}

    except Exception as e:
        return {"error": str(e)}
