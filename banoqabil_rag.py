"""
Website (JSON) RAG assistant (terminal only, no frontend).

Stack (same as your PDF version):
    LLM         : Groq  -> openai/gpt-oss-20b via ChatOpenAI (OpenAI-compatible endpoint)
    Embeddings  : Google Gemini -> models/gemini-embedding-001
    Vector store: Pinecone
    Chunking    : RecursiveCharacterTextSplitter

Input: the JSON produced by the scraper, a list of objects like
    [{"url": "https://banoqabil.pk/about", "title": "About", "text": "..."}, ...]

Usage:
    python json_rag.py banoqabil_kb.json      # one or more JSON files and/or folders
    python json_rag.py                        # no arguments -> uses banoqabil_kb.json if it exists,
                                              # otherwise the script asks for a path

Required in your .env file:
    OPENAI_API_KEY=...    # your Groq key (same variable name as in the notebook)
    GOOGLE_API_KEY=...    # Gemini embeddings
    PINECONE_API_KEY=...
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
import faiss

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings

# --------------------------------------------------------------------------- #
# Settings (change these if you like)
# --------------------------------------------------------------------------- #
DEFAULT_JSON = "banoqabil_kb.json"

LLM_MODEL = "openai/gpt-oss-20b"
LLM_BASE_URL = "https://api.groq.com/openai/v1"
EMBEDDING_MODEL = "models/gemini-embedding-001"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100  # website text reads better with a bit more overlap than 20
TOP_K = 4  # how many chunks are sent to the LLM for each question

# Same index as the PDF script is fine: each dataset lives in its own namespace.
# (Pinecone's free plan only allows a few indexes, so reusing one is handy.)
PINECONE_INDEX_NAME = "pdf-rag-index"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"  # the region available on Pinecone's free plan

UPLOAD_BATCH_SIZE = 50  # chunks embedded + uploaded per request

PROMPT_TEMPLATE = """
You are the assistant for the Bano Qabil website (a free IT training program by Alkhidmat
Foundation Pakistan). You are a Multi-Lingual Assistant. Give the answer in the language of
the question.
Answer the question based on the context below. If you can't
answer the question, reply "I don't know".



Context: {context}

Question: {question}
"""


class PlainListEmbeddings(GoogleGenerativeAIEmbeddings):
    """
    Convert embedding vectors to normal Python float lists.
    Process documents slowly to respect Google's free-tier rate limit.
    """

    def embed_query(self, *args, **kwargs):
        return [
            float(x)
            for x in super().embed_query(*args, **kwargs)
        ]

    def embed_documents(self, texts, **kwargs):
        vectors = []

        for i, text in enumerate(texts):
            for attempt in range(5):
                try:
                    result = super().embed_documents([text], **kwargs)
                    vectors.append([float(x) for x in result[0]])
                    time.sleep(1.2)
                    break

                except Exception as exc:
                    if "429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc):
                        raise

                    if attempt == 4:
                        raise

                    wait = 65
                    print(f"  Rate limit reached. Waiting {wait} seconds...")
                    time.sleep(wait)

            if (i + 1) % 20 == 0:
                print(f"  Embedded {i + 1}/{len(texts)} chunks")

        return vectors

# --------------------------------------------------------------------------- #
# Step 1: find and read the JSON files
# --------------------------------------------------------------------------- #
def clean_path(raw):
    """Remove quotes that appear when you drag-and-drop or copy a path."""
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def ask_for_paths():
    if Path(DEFAULT_JSON).is_file():
        print(f"No path given, using default file: {DEFAULT_JSON}")
        return [DEFAULT_JSON]
    print("Enter the path of a JSON file (or a folder containing JSON files).")
    print("Press Enter on an empty line when you are done.\n")
    raw_paths = []
    while True:
        line = input(f"JSON path #{len(raw_paths) + 1}: ").strip()
        if not line:
            break
        raw_paths.append(line)
    return raw_paths


def resolve_json_paths(raw_paths):
    """Turn user input into a de-duplicated list of existing JSON files."""
    found = []
    for raw in raw_paths:
        path = clean_path(raw)
        if path.is_dir():
            files = sorted(path.glob("*.json"))
            if not files:
                print(f"  [skip] No JSON files in folder: {path}")
            found.extend(files)
        elif path.is_file() and path.suffix.lower() == ".json":
            found.append(path)
        else:
            print(f"  [skip] Not a JSON file or folder: {path}")

    unique, seen = [], set()
    for p in found:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def load_json_files(json_paths):
    """Load every page record as a Document with metadata: source URL + title."""
    documents = []
    for path in json_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [skip] Could not read {path.name}: {exc}")
            continue

        if isinstance(records, dict):  # allow a single object too
            records = [records]

        kept = 0
        for rec in records:
            if not isinstance(rec, dict):
                continue
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            documents.append(
               Document(
                    page_content=text,
                    metadata={
                        "source": rec.get("url") or path.name,
                        "title": rec.get("title") or "",
                    },
                )
            )
            kept += 1
        print(f"  Loaded {path.name}: {kept}/{len(records)} pages with text")
        if kept == 0:
            print(f"  [warning] {path.name} has no usable 'text' fields. Skipped.")
    return documents


def fingerprint(json_paths):
    """Hash of the JSON contents. Same data -> same Pinecone namespace -> no re-embedding."""
    sha = hashlib.sha256()
    for path in sorted(json_paths, key=lambda p: p.name):
        sha.update(path.name.encode("utf-8"))
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(block)
    return sha.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Step 2: Pinecone
# --------------------------------------------------------------------------- #
def ensure_index(pc, dimension):
    """Create the Pinecone index if needed, and check its dimension matches the embeddings."""
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        print(f"  Creating Pinecone index '{PINECONE_INDEX_NAME}' (dimension {dimension})...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)
    else:
        existing = pc.describe_index(PINECONE_INDEX_NAME).dimension
        if existing != dimension:
            sys.exit(
                f"Pinecone index '{PINECONE_INDEX_NAME}' has dimension {existing}, but "
                f"{EMBEDDING_MODEL} produces {dimension}. Delete that index or change "
                f"PINECONE_INDEX_NAME at the top of the script."
            )
    return pc.Index(PINECONE_INDEX_NAME)


def namespace_vector_count(index, namespace):
    stats = index.describe_index_stats()
    summary = stats.namespaces.get(namespace)
    return summary.vector_count if summary else 0


def upload_chunks(vectorstore, chunks, ids):
    """Embed and upload in small batches, retrying on rate limits."""
    total = len(chunks)
    for start in range(0, total, UPLOAD_BATCH_SIZE):
        batch = chunks[start:start + UPLOAD_BATCH_SIZE]
        batch_ids = ids[start:start + UPLOAD_BATCH_SIZE]
        for attempt in range(1, 6):
            try:
                vectorstore.add_documents(batch, ids=batch_ids)
                break
            except Exception as exc:  # usually a rate limit
                if attempt == 5:
                    raise
                wait = 10 * attempt
                print(f"  [retry {attempt}/4] {type(exc).__name__}: waiting {wait}s...")
                time.sleep(wait)
        print(f"  Uploaded {min(start + UPLOAD_BATCH_SIZE, total)}/{total} chunks")


def wait_until_searchable(index, namespace, expected, timeout=60):
    """Pinecone is eventually consistent; wait until the new vectors can be queried."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if namespace_vector_count(index, namespace) >= expected:
            return
        time.sleep(2)


# --------------------------------------------------------------------------- #
# Step 3: question answering
# --------------------------------------------------------------------------- #
def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('title') or 'Page'} - {d.metadata.get('source')}]\n{d.page_content}"
        for d in docs
    )


def format_sources(docs):
    seen, lines = set(), []
    for d in docs:
        url = d.metadata.get("source")
        if url in seen:
            continue
        seen.add(url)
        title = d.metadata.get("title") or "Page"
        lines.append(f"  - {title}: {url}")
    return "\n".join(lines)


def main():
    load_dotenv(override=True)

    llm_key = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
    missing = []
    if not llm_key:
        missing.append("OPENAI_API_KEY (your Groq key)")
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("PINECONE_API_KEY"):
        missing.append("PINECONE_API_KEY")
    if missing:
        sys.exit("Missing in your .env file: " + ", ".join(missing))

    # ---- get the JSON data ------------------------------------------------ #
    raw_paths = sys.argv[1:] or ask_for_paths()
    json_paths = resolve_json_paths(raw_paths)
    if not json_paths:
        sys.exit("No valid JSON files given.")

    print("\nReading JSON...")
    documents = load_json_files(json_paths)
    if not documents:
        sys.exit("No text could be extracted from the given JSON files.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print(f"  Split into {len(chunks)} chunks")

 # ---- embeddings locally ------------------------------------------ #
    print("\nGenerating embeddings locally...")

    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
    local_vectors = embeddings.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    print(f"Generated embeddings for {len(local_vectors)} chunks")
    # ---- Store embeddings in FAISS ----
    import numpy as np

    vectors = np.array(local_vectors, dtype="float32")
    dimension = vectors.shape[1]

    faiss_index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(vectors)
    faiss_index.add(vectors)
    faiss.write_index(faiss_index, "banoqabil_faiss.index")

    print(f"Stored {faiss_index.ntotal} vectors in FAISS")

    # ---- the chain (same shape as the notebook) -------------------------- #
    model = ChatOpenAI(
        openai_api_key=llm_key,
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | model | StrOutputParser()
    

    # ---- question loop --------------------------------------------------- #
    print("\nReady. Ask questions about Bano Qabil. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        try:
            query_vector = np.array(
                [embeddings.embed_query(question)],
                dtype="float32"
            )

            faiss.normalize_L2(query_vector)
            scores, indices = faiss_index.search(query_vector, TOP_K)

            docs = [chunks[i] for i in indices[0] if i != -1]

            print("\nAnswer: ", end="", flush=True)
            answer = ""
            for piece in chain.stream({"context": format_docs(docs), "question": question}):
                print(piece, end="", flush=True)
                answer += piece
            print()

            if docs and not answer.strip().lower().startswith("i don't know"):
                print("\nSources:")
                print(format_sources(docs))
        except KeyboardInterrupt:
            print("\n[interrupted]")
        except Exception as exc:
            print(f"\n[error] {type(exc).__name__}: {exc}")

    print("Bye!")


if __name__ == "__main__":
    main()