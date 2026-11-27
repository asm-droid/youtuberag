import re
import os
import time
from functools import lru_cache

import requests
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
from groq import Groq
from langchain_core.documents import Document
import torch
print("torch threads:", torch.get_num_threads(), "| cpu count:", os.cpu_count())

load_dotenv()
import time

def retrieve_relevant_chunks(question, video_index):
    chunks = video_index["chunks"]
    vectorstore = video_index["vectorstore"]
    bm25 = video_index["bm25"]

    t = time.time()
    semantic_documents = semantic_search(question, vectorstore, k=25)
    print(f"[timing] semantic search: {time.time() - t:.1f}s")

    t = time.time()
    keyword_chunks = keyword_search(question, chunks, bm25, k=25)
    print(f"[timing] keyword search: {time.time() - t:.1f}s")

    fused_documents = reciprocal_rank_fusion(semantic_documents, keyword_chunks)
    expanded_documents = add_neighbor_chunks(fused_documents[:15], chunks, neighbor_distance=1)
    combined_documents = fused_documents[:25] + expanded_documents

    unique_documents, seen_texts = [], set()
    for document in combined_documents:
        text = document.page_content.strip()
        if text and text not in seen_texts:
            seen_texts.add(text)
            unique_documents.append(document)

    t = time.time()
    ranked_documents = rerank_documents(question, unique_documents, top_n=10)
    print(f"[timing] rerank ({len(unique_documents)} pairs): {time.time() - t:.1f}s")

    return ranked_documents
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables.")

# ---- Retrieval settings (v1 values, tuned for accuracy) ----
SEMANTIC_K = 25          # candidates from vector search
KEYWORD_K = 25           # candidates from BM25
FUSED_KEEP = 25          # top fused results kept
NEIGHBOR_SEEDS = 15      # how many top results get neighbor chunks added
RERANK_TOP_N = 10        # final chunks sent to the LLM
MAX_CONTEXT_CHARS = 18000


def extract_video_id(url):
    if not url:
        return None

    patterns = [
        r"(?:youtube\.com/watch\?v=)([^&]+)",
        r"(?:youtu\.be/)([^?&]+)",
        r"(?:youtube\.com/shorts/)([^?&]+)",
        r"(?:youtube\.com/embed/)([^?&]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    return None


@lru_cache(maxsize=1)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@lru_cache(maxsize=1)
def load_groq():
    return Groq(api_key=GROQ_API_KEY)


def get_transcript(video_id):
    api_key = os.getenv("FREETRANSCRIPT_API_KEY")

    if not api_key:
        raise Exception("FREETRANSCRIPT_API_KEY is missing.")

    response = requests.get(
        "https://api.freetranscriptapi.com/v1/transcript",
        params={
            "video_url": video_id,
            "lang": "en"
        },
        headers={
            "Authorization": f"Bearer {api_key}"
        },
        timeout=30
    )

    if not response.ok:
        try:
            error_data = response.json()
        except ValueError:
            raise Exception(
                f"FreeTranscriptAPI error {response.status_code}: {response.text}"
            )
        raise Exception(f"FreeTranscriptAPI error: {error_data}")

    data = response.json()
    transcript_data = data.get("transcript")

    if not transcript_data:
        raise Exception("No transcript found.")

    text = " ".join(
        item["text"].strip()
        for item in transcript_data
        if item.get("text")
    )

    if not text.strip():
        raise Exception("Transcript is empty.")

    print("Transcript length:", len(text))

    return text


def create_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )

    documents = splitter.create_documents([text])

    return [
        {
            "id": index,
            "text": document.page_content.strip()
        }
        for index, document in enumerate(documents)
        if document.page_content.strip()
    ]


def tokenize(text):
    return re.findall(r"\b[\w'-]+\b", text.lower())


def build_video_index(video_id):
    t = time.perf_counter()
    transcript = get_transcript(video_id)
    print(f"[timing] transcript fetch: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    chunks = create_chunks(transcript)

    if not chunks:
        raise ValueError("No usable transcript chunks found.")

    chunk_texts = [chunk["text"] for chunk in chunks]
    print(f"[timing] chunking: {time.perf_counter() - t:.1f}s ({len(chunks)} chunks)")

    t = time.perf_counter()
    vectorstore = FAISS.from_texts(
        chunk_texts,
        embedding=load_embeddings()
    )
    print(f"[timing] embedding + FAISS: {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    bm25 = BM25Okapi([tokenize(text) for text in chunk_texts])
    print(f"[timing] BM25 build: {time.perf_counter() - t:.1f}s")

    # Precomputed once per video so neighbor lookup is O(1) per chunk
    text_to_index = {
        chunk["text"]: chunk["id"]
        for chunk in chunks
    }

    return {
        "chunks": chunks,
        "chunk_texts": chunk_texts,
        "vectorstore": vectorstore,
        "bm25": bm25,
        "text_to_index": text_to_index
    }


def semantic_search(question, vectorstore, k=SEMANTIC_K):
    return vectorstore.similarity_search(question, k=k)


def keyword_search(question, chunks, bm25, k=KEYWORD_K):
    question_tokens = tokenize(question)
    scores = bm25.get_scores(question_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    return [
        {
            "id": index,
            "text": chunks[index]["text"]
        }
        for index in ranked_indices[:k]
    ]


def reciprocal_rank_fusion(semantic_documents, keyword_chunks, k=60):
    scores = {}
    documents = {}

    for rank, document in enumerate(semantic_documents, start=1):
        text = document.page_content.strip()

        if not text:
            continue

        documents[text] = document
        scores[text] = scores.get(text, 0) + 1 / (k + rank)

    for rank, chunk in enumerate(keyword_chunks, start=1):
        text = chunk["text"].strip()

        if not text:
            continue

        if text not in documents:
            documents[text] = Document(page_content=text)

        scores[text] = scores.get(text, 0) + 1 / (k + rank)

    return sorted(
        documents.values(),
        key=lambda document: scores[document.page_content.strip()],
        reverse=True
    )


def add_neighbor_chunks(
    ranked_documents,
    all_chunks,
    text_to_index,
    neighbor_distance=1
):
    selected_indices = set()

    for document in ranked_documents:
        text = document.page_content.strip()

        if text not in text_to_index:
            continue

        current_index = text_to_index[text]

        start = max(0, current_index - neighbor_distance)
        end = min(len(all_chunks), current_index + neighbor_distance + 1)

        for index in range(start, end):
            selected_indices.add(index)

    return [
        Document(page_content=all_chunks[index]["text"])
        for index in sorted(selected_indices)
    ]


def rerank_documents(question, documents, top_n=RERANK_TOP_N):
    if not documents:
        return []

    reranker = load_reranker()

    pairs = [
        (question, document.page_content)
        for document in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked[:top_n]


def retrieve_relevant_chunks(question, video_index):
    chunks = video_index["chunks"]
    vectorstore = video_index["vectorstore"]
    bm25 = video_index["bm25"]
    text_to_index = video_index["text_to_index"]

    semantic_documents = semantic_search(question, vectorstore)
    keyword_chunks = keyword_search(question, chunks, bm25)

    fused_documents = reciprocal_rank_fusion(
        semantic_documents,
        keyword_chunks
    )

    expanded_documents = add_neighbor_chunks(
        fused_documents[:NEIGHBOR_SEEDS],
        chunks,
        text_to_index,
        neighbor_distance=1
    )

    combined_documents = fused_documents[:FUSED_KEEP] + expanded_documents

    unique_documents = []
    seen_texts = set()

    for document in combined_documents:
        text = document.page_content.strip()

        if text and text not in seen_texts:
            seen_texts.add(text)
            unique_documents.append(document)

    return rerank_documents(question, unique_documents, top_n=RERANK_TOP_N)


def generate_answer(question, ranked_documents):
    if not ranked_documents:
        return "I couldn't find a clear answer in the video."

    context_parts = []

    for index, (document, score) in enumerate(ranked_documents, start=1):
        text = document.page_content.strip()

        if text:
            context_parts.append(f"[Evidence {index}]\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    context = context[:MAX_CONTEXT_CHARS]

    prompt = f"""
You are a precise question-answering assistant for YouTube videos.

Answer the user's question using ONLY the supplied evidence.

USER QUESTION:

{question}

SUPPLIED EVIDENCE:

{context}

INSTRUCTIONS:

1. Answer the exact question directly.
2. Do not use outside knowledge.
3. Do not guess or invent missing information.
4. For questions containing words such as after, before, next,
   previous, first, second, later, earlier, following, or preceding,
   carefully reconstruct the sequence from the evidence.
5. If multiple evidence passages describe the same event, combine them.
6. If the evidence contains a transcription error or inconsistent spelling,
   use surrounding evidence to understand the intended entity, but do not
   invent unsupported facts.
7. Give the direct answer first.
8. Normally answer in 1-3 concise sentences.
9. Do not mention transcript, evidence, chunks, FAISS, BM25, embeddings,
   reranking, RAG, context, or retrieval.
10. Do not repeat the user's question.
11. If the supplied information genuinely does not support an answer, say:
    I couldn't find a clear answer in the video.
"""

    try:
        response = load_groq().chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1,
            seed=42,
            reasoning_effort="low",
            include_reasoning=False,
            max_completion_tokens=500
        )

        answer = response.choices[0].message.content

        if not answer:
            return "I couldn't find a clear answer in the video."

        answer = re.sub(
            r"^\s*\*?(FINAL ANSWER|ANSWER)\s*\*?:\s*",
            "",
            answer.strip(),
            flags=re.IGNORECASE
        )

        return answer.strip()

    except Exception as e:
        raise Exception(f"Groq error: {str(e)}") from e
