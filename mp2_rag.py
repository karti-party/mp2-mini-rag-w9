"""MP2 - Mini-RAG: ask questions about five Sherlock Holmes story summaries.

Pipeline:
    corpus/*.txt -> chunks -> embeddings -> Qdrant
                                              |
                          question -> retrieve -> answer + citations

Commands:
    python mp2_rag.py ingest     build the Qdrant collection (run once)
    python mp2_rag.py ask        interactive question loop
    python mp2_rag.py validate   run the predefined and learner questions

Setup: see README.md. Credentials come from the environment or a .env file.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional; `source .env` also works
    pass

# --- Configuration -----------------------------------------------------

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
LOCAL_QDRANT_DIR  = Path(__file__).parent / "qdrant_local"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 600   # characters
EMBED_BATCH_SIZE  = 100   # texts per embeddings request

openai = OpenAI()

# Qdrant Cloud or Docker when QDRANT_URL is set, otherwise an on-disk
# local database next to this script (same client API, no server needed).
if os.environ.get("QDRANT_URL"):
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"],
                          api_key=os.environ.get("QDRANT_API_KEY"))
else:
    qdrant = QdrantClient(path=str(LOCAL_QDRANT_DIR))
    atexit.register(qdrant.close)  # release the local database cleanly on exit


# --- Step 1: Load the corpus -------------------------------------------

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in corpus_dir.

    Returns one dict per file with: source (filename), title (first
    non-empty line) and text (full content).
    """
    docs = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title = next(line.strip() for line in text.splitlines() if line.strip())
        docs.append({"source": path.name, "title": title, "text": text})
    return docs


# --- Step 2: Chunk each document ---------------------------------------

def _is_heading(block: str) -> bool:
    """A heading is a one-line block, under 70 chars, with no end punctuation."""
    return "\n" not in block and len(block) < 70 and not block.endswith((".", ",", ";", ":", "!", "?", '"'))


def _pack_paragraphs(paragraphs: list[str]) -> list[str]:
    """Pack whole paragraphs into pieces of up to TARGET_CHUNK_SIZE characters.

    A paragraph is never cut. One that is already longer than the target
    simply becomes a piece of its own.
    """
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + 2 + len(paragraph) > TARGET_CHUNK_SIZE:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into chunks that never cross a section heading.

    Within a section, whole paragraphs are packed up to TARGET_CHUNK_SIZE.

    Every chunk is a dict with: source, title, section, text.
    """
    blocks = [b.strip() for b in doc["text"].split("\n\n") if b.strip()]
    sections: list[tuple[str, list[str]]] = [("Opening", [])]
    for block in blocks[1:]:                      # blocks[0] is the story title
        if _is_heading(block):
            sections.append((block, []))
        else:
            sections[-1][1].append(block)

    chunks = []
    for name, paragraphs in sections:
        for piece in _pack_paragraphs(paragraphs):
            chunks.append({"source": doc["source"], "title": doc["title"],
                           "section": name, "text": piece})
    return chunks


# --- Step 3: Embed text ------------------------------------------------

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts with OpenAI, in batches. Returns vectors in input order."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        response = openai.embeddings.create(model=EMBEDDING_MODEL,
                                            input=texts[i:i + EMBED_BATCH_SIZE])
        vectors.extend(item.embedding for item in response.data)
    return vectors


# --- Step 4: Set up the Qdrant collection ------------------------------

def setup_collection() -> None:
    """Create the collection, replacing any earlier one of the same name."""
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


# --- Step 5: Ingest chunks into Qdrant ---------------------------------

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert it into Qdrant.

    The embedded text starts with the story title, so a chunk like
    "He had the stone..." still says which story it belongs to. The section
    name is left out so it can't pull a question toward the wrong section.
    """
    inputs = [f"{c['title']}\n{c['text']}" for c in chunks]
    vectors = embed_texts(inputs)
    points = [PointStruct(id=str(uuid.uuid4()), vector=vec, payload=chunk)
              for chunk, vec in zip(chunks, vectors)]
    qdrant.upsert(COLLECTION_NAME, points=points)


# --- Step 6: Retrieve --------------------------------------------------

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Return the top-k chunks for a query, each with its similarity score."""
    query_vector = embed_texts([query])[0]
    hits = qdrant.query_points(COLLECTION_NAME, query=query_vector,
                               limit=k, with_payload=True).points
    return [{**hit.payload, "score": round(hit.score, 4)} for hit in hits]


# --- Step 7: Generate the answer ---------------------------------------

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """Retrieve context, ask the LLM, and return answer plus citations."""
    start = time.perf_counter()
    chunks = retrieve(question, k=k)
    context = "\n\n".join(f"[Source: {c['title']} — {c['section']}]\n{c['text']}"
                          for c in chunks)
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"<excerpts>\n{context}\n</excerpts>\n\nQuestion: {question}"},
        ],
    )
    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "citations": chunks,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }


# --- Validation harness (provided - do not modify) ---------------------

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# --- CLI (provided - do not modify) ------------------------------------

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
