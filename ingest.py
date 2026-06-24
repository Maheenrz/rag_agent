import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Constants ─────────────────────────────────────────────────────────────────
DOCUMENTS_DIR = "docs"
COLLECTION_NAME = "rag_docs"

# ── Models & DB ───────────────────────────────────────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name=COLLECTION_NAME)

# ── Splitter ──────────────────────────────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", " ", ""]
)


# ── Text extraction ───────────────────────────────────────────────────────────
def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    else:
        return None


# ── Already ingested? ─────────────────────────────────────────────────────────
def already_ingested(filename):
    results = collection.get(where={"source": filename})
    return len(results["ids"]) > 0


# ── Ingest one file ───────────────────────────────────────────────────────────
def ingest_file(filepath):
    filename = os.path.basename(filepath)

    if already_ingested(filename):
        print(f"Skipping (already ingested): {filename}")
        return

    try:
        text = extract_text(filepath)
        if not text or not text.strip():
            print(f"Skipping (no extractable text): {filename}")
            return

        chunks = splitter.split_text(text)
        print(f"Reading: {filename} → {len(chunks)} chunks")

        embeddings = model.encode(chunks, show_progress_bar=True).tolist()

        ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"  → stored in ChromaDB ✓")

    except Exception as e:
        print(f"  ERROR ingesting {filename}: {e}")


# ── Ingest all ────────────────────────────────────────────────────────────────
def ingest_all():
    files = os.listdir(DOCUMENTS_DIR)
    supported = [f for f in files if f.endswith((".pdf", ".txt"))]

    if not supported:
        print("No supported files found in documents/")
        return

    for filename in supported:
        filepath = os.path.join(DOCUMENTS_DIR, filename)
        ingest_file(filepath)

    print(f"\nDone. Total chunks in DB: {collection.count()}")


if __name__ == "__main__":
    ingest_all()