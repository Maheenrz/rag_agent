# RAG Document Agent

A retrieval-augmented generation system that addresses two documented failure modes in standard RAG implementations: the Lost in the Middle problem and vague query formulation.

## The Problem

Standard RAG — embed query, fetch top chunks, send to LLM — breaks in two predictable ways in production.

**Lost in the Middle (Liu et al., 2023):** When you retrieve 10-20 chunks and pass them as context, LLMs pay strong attention to the beginning and end of the prompt and largely ignore the middle. If the correct answer sits at chunk 7 of 15, the model misses it. This is not a prompt engineering issue — it is a documented property of transformer attention over long contexts.

**Vague query formulation:** Real users do not type clean search strings. A query like "what did it say about the security thing from earlier" has zero semantic overlap with document vocabulary. Raw vector search returns nothing useful.

## Architecture

```
User query
    ↓
Query rewriting — LLM decomposes vague query + history into precise sub-queries
    ↓
Multi-query vector search — each sub-query hits ChromaDB independently
    ↓
Deduplication — chunk IDs tracked across search passes, no duplicates
    ↓
FlashRank reranking — cross-encoder re-scores all candidates against original query
    ↓
Top-3 selection — only highest-relevance chunks reach the LLM
    ↓
LLM answer — grounded strictly in retrieved context, with source citations
```

## What each component does and why

**RecursiveCharacterTextSplitter (1000 chars, 200 overlap):** Tries paragraph boundaries first, then line breaks, then sentences, falling back to characters only as a last resort. Chunks rarely cut mid-sentence. The 200-char overlap prevents answers from being split across chunk boundaries.

**all-MiniLM-L6-v2:** 384-dimensional sentence embeddings. Fast, runs locally, no API cost. Good semantic coverage for technical text.

**ChromaDB:** Persistent local vector store. Cosine similarity search across all stored embeddings. Retrieves top 20 candidates — a wide net intentionally, because vector search is fast but approximate.

**FlashRank:** CPU-based cross-encoder reranker. Unlike bi-encoders that embed query and chunk separately, a cross-encoder reads them together as a pair and produces a single relevance score. Slower per chunk but significantly more accurate. Collapses 20 candidates to top 3.

**Query rewriting:** GPT-4o-mini decomposes the user's message and last 4 turns of conversation history into 2-3 standalone search queries. Handles vague follow-ups, compound questions, and context-dependent references.

**Fallback handling:** If FlashRank fails, retriever falls back to vector similarity scores. If retrieval returns nothing above threshold, agent responds with an explicit "insufficient information" message rather than hallucinating.

## Project structure

```
rag_agent/
├── ingest.py       — PDF/TXT ingestion, chunking, embedding, ChromaDB storage
├── retriever.py    — vector search + FlashRank reranking pipeline
├── agent.py        — RAGAgent class: query rewriting, multi-search, LLM answer
├── evaluator.py    — side-by-side comparison of basic vs production retrieval
├── app.py          — Streamlit UI
├── docs/           — place PDFs here before running ingest.py
├── chroma_db/      — auto-created by ChromaDB on first ingest
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/Maheenrz/rag_agent
cd rag_agent
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

echo "GITHUB_TOKEN=your_token_here" > .env

# Place PDFs in docs/ then:
python ingest.py

# Run evaluator to see basic vs production comparison
python evaluator.py

# Launch UI
streamlit run app.py
```

## Stack

- Python 3.11
- sentence-transformers — local embeddings (all-MiniLM-L6-v2)
- ChromaDB — persistent vector store
- FlashRank — CPU cross-encoder reranker
- GPT-4o-mini via GitHub Models — query rewriting and answer generation
- LangChain text splitters — recursive character chunking
- Streamlit — frontend UI

## Design decisions

**Why retrieve 20, rerank to 3?** Vector embeddings are fast but imprecise at the margin. The top 20 by cosine similarity includes noise. The cross-encoder is slower but reads query and chunk together, producing more accurate relevance scores. The combination gives breadth at the retrieval stage and precision at the generation stage.

**Why multi-query instead of single query?** A single query embeds one semantic angle. Compound or vague questions have multiple relevant angles. Running 2-3 rewritten queries independently and deduplicating results covers the question space more completely.

**Why chunk overlap?** Without overlap, a sentence cut at a chunk boundary never appears complete in any chunk. 200-char overlap ensures no answer is permanently fragmented.

## Limitations

- Chat history is in-memory only — resets on restart
- No hybrid search — keyword matching (BM25) is not implemented
- No response validation or fact-checking
- Evaluation uses keyword-based scoring, not human ground truth annotation
- API cost scales with query count due to multi-query rewriting

## References

- Lewis et al. (2020) — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401
- Liu et al. (2023) — Lost in the Middle: How Language Models Use Long Contexts. https://arxiv.org/abs/2307.03172