import chromadb
from sentence_transformers import SentenceTransformer
from flashrank import Ranker, RerankRequest
import logging

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Constants 
COLLECTION_NAME = "rag_docs"
VECTOR_TOP_K = 20     # retrieve more, then rerank down
RERANK_TOP_K = 3      # keep only the best after reranking
SCORE_THRESHOLD = 0.2 # below this = not relevant enough

# ── Load model and DB 
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name=COLLECTION_NAME)
reranker = Ranker()


# ── Retrieve + Rerank 
def retrieve(query: str, top_k: int = VECTOR_TOP_K, threshold: float = SCORE_THRESHOLD):
    """
    Retrieve relevant chunks from ChromaDB.
    
    1. Embed query
    2. Vector search (top 20)
    3. Rerank with FlashRank (keep top 3)
    4. Filter by score threshold
    5. Return sorted results
    """
    try:
        # 1. Embed query
        query_embedding = model.encode(query).tolist()

        # 2. Vector search — cast wide net (top 20)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=VECTOR_TOP_K,
            include=["documents", "metadatas", "distances"]
        )

        chunks = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        if not chunks:
            logger.warning(f"No chunks found for query: {query}")
            return []

        # 3. Build passages for reranker
        passages = [
            {
                "id": i,
                "text": chunk,
                "meta": {
                    "source": metadatas[i]["source"],
                    "chunk_index": metadatas[i]["chunk_index"],
                    "vector_score": round(1 - distances[i], 4)
                }
            }
            for i, chunk in enumerate(chunks)
        ]

        # 4. Rerank — cross-encoder scores each passage against query
        try:
            rerank_request = RerankRequest(query=query, passages=passages)
            reranked = reranker.rerank(rerank_request)
        except Exception as e:
            logger.error(f"FlashRank reranking failed: {e}. Falling back to vector scores.")
            # Fallback: sort by vector score if reranking fails
            reranked = sorted(passages, key=lambda x: x["meta"]["vector_score"], reverse=True)

        # 5. Take top 3 after reranking, apply score threshold
        retrieved = []
        for r in reranked[:RERANK_TOP_K]:
            score = r.get("score", r.get("meta", {}).get("vector_score", 0))
            
            # Use the dynamically passed threshold parameter instead of a hardcoded constant
            if score < threshold:
                continue
                
            retrieved.append({
                "chunk": r.get("text", r.get("chunk", "")),
                "source": r.get("meta", {}).get("source", "unknown"),
                "chunk_index": r.get("meta", {}).get("chunk_index", 0),
                "vector_score": r.get("meta", {}).get("vector_score", 0),
                "rerank_score": round(score, 4)
            })
        return retrieved

    except Exception as e:
        logger.error(f"Retrieval failed for query '{query}': {e}")
        return []


# ── Test 
if __name__ == "__main__":
    query = "What is DevSecOps?"
    results = retrieve(query)

    if not results:
        print("No relevant chunks found above threshold.")
    else:
        for i, r in enumerate(results):
            print(f"\n--- Result {i+1} ---")
            print(f"Source: {r['source']} | Chunk: {r['chunk_index']}")
            print(f"Vector score: {r['vector_score']} | Rerank score: {r['rerank_score']}")
            print(r['chunk'][:200])