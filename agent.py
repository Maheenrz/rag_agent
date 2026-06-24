# import os
# from openai import OpenAI
# from retriever import retrieve
# from dotenv import load_dotenv

# load_dotenv()  

# # ── Client
# client = OpenAI(
#     api_key=os.environ.get("GITHUB_TOKEN"),
#     base_url="https://models.inference.ai.azure.com",
# )


# # ── Build context from retrieved chunks
# def build_context(retrieved_chunks):
#     context = ""
#     for i, r in enumerate(retrieved_chunks):
#         context += f"[Source {i+1}: {r['source']}, chunk {r['chunk_index']}]\n"
#         context += r["chunk"] + "\n\n"
#     print(context)    
#     return context.strip()


# # ── Main agent function
# def answer(query: str):
#     # 1. Retrieve relevant chunks
#     retrieved = retrieve(query)

#     # 2. Fallback if nothing retrieved
#     if not retrieved:
#         return {
#             "answer": "I don't have enough relevant information in my documents to answer this question.",
#             "sources": [],
#         }

#     # 3. Build context string
#     context = build_context(retrieved)

#     # 4. Build prompt
#     system_prompt = """You are a helpful assistant that answers questions strictly based on the provided document context.
# If the answer is not in the context, say 'I don't have enough information to answer this.'
# Always cite which source you used at the end of your answer."""

#     user_prompt = f"""Context:
# {context}

# Question: {query}

# Answer based only on the context above:"""

#     # 5. LLM call
#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt},
#         ],
#         temperature=0.1,
#     )

#     answer_text = response.choices[0].message.content

#     # 6. Return answer + sources
#     sources = [f"{r['source']} (chunk {r['chunk_index']})" for r in retrieved]

#     return {"answer": answer_text, "sources": sources}


# # ── Test
# if __name__ == "__main__":
#     query = "What is DevSecOps?"
#     result = answer(query)

#     print("\n=== ANSWER ===")
#     print(result["answer"])
#     print("\n=== SOURCES ===")
#     for s in result["sources"]:
#         print(f"  - {s}")



# Production graded code for the RAG agent 
from openai import OpenAI
from retriever import retrieve
from dotenv import load_dotenv
import os

load_dotenv()  

os.environ["TOKENIZERS_PARALLELISM"] = "false"

class RAGAgent:
    def __init__(self):
        # Added explicit timeout configurations to handle slow server spikes
        self.client = OpenAI(
            api_key=os.environ.get("GITHUB_TOKEN"),
            base_url="https://models.inference.ai.azure.com",
            timeout=30.0, # Give the API up to 30 seconds before timing out
            max_retries=2  # Automatically try again twice if a network failure occurs
        )
        self.chat_history = []

    def rewrite_query(self, original_query: str):
        if not self.chat_history:
            prompt = f"""You are an advanced search query decomposer.
Your task is to break down the user's question into one or more distinct, standalone search queries for a vector database.

Rules:
1. Carefully analyze the question. If it contains multiple distinct parts, requirements, or concepts, generate a separate search query for EACH concept.
2. If the query is simple, generate only 1 or 2 queries.
3. Output your queries as a clean, plain text list with one query per line, starting with a hyphen (-). Do not include any other text, numbers, or introductions.

User Question: {original_query}
Queries:"""
        else:
            history_text = ""
            for msg in self.chat_history[-4:]:
                role = "User" if msg["role"] == "user" else "Assistant"
                history_text += f"{role}: {msg['content']}\n"

            prompt = f"""You are an advanced conversational search query decomposer.
Given the conversation history and a new follow-up question, break it down into one or more distinct, standalone search queries to fetch all required context from a vector database.

Rules:
1. Generate a separate search query for EACH distinct technical concept or question segment introduced.
2. Output your queries as a clean, plain text list with one query per line, starting with a hyphen (-). Do not include any other text.

Conversation history:
{history_text}

Follow-up question: {original_query}
Queries:"""

        # ADDED: Try/Except Block to handle network timeouts gracefully
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150 # Guardrail against accidental infinite generation loops
            )
            
            raw_output = response.choices[0].message.content
            search_queries = []
            for line in raw_output.splitlines():
                if line.strip().startswith("-"):
                    clean_q = line.replace("-", "", 1).strip()
                    if clean_q:
                        search_queries.append(clean_q)
                        
            if not search_queries:
                return [original_query]
                
            print(f"[Dynamic Sub-Queries Generated]: {search_queries}")
            return search_queries

        except Exception as e:
            # Fallback Safeguard: If the endpoint is down or timing out,
            # bypass query transformation and return the raw query so the system stays up!
            print(f"⚠️ [API Warning] Query decomposition timed out or failed: {e}. Falling back to raw search query.")
            return [original_query]

    def build_context(self, retrieved_chunks):
        context = ""
        for i, r in enumerate(retrieved_chunks):
            context += f"[Source {i+1}: {r['source']}, chunk {r['chunk_index']}]\n"
            context += r["chunk"] + "\n\n"
        return context.strip()
    
    def query(self, user_query: str):
        # 1. Generate multiple search angles
        search_queries = self.rewrite_query(user_query)
        
        all_retrieved_chunks = []
        seen_chunk_ids = set()

        # 2. Search ChromaDB for EVERY query variation (Multi-Search)
        for q in search_queries:
            # Pass threshold=0.0 so retriever.py doesn't prematurely kill candidate variations
            chunks = retrieve(q, threshold=0.0)
            for chunk in chunks:
                unique_id = f"{chunk['source']}_{chunk['chunk_index']}"
                if unique_id not in seen_chunk_ids:
                    seen_chunk_ids.add(unique_id)
                    all_retrieved_chunks.append(chunk)            

        all_retrieved_chunks.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)

        # ADD THIS temporarily
        print(f"Total candidates: {len(all_retrieved_chunks)}")
        for c in all_retrieved_chunks[:5]:
            print(f"  Score: {c['rerank_score']} | Chunk: {c['chunk_index']} | Preview: {c['chunk'][:80]}")

        retrieved = all_retrieved_chunks[:3]

        if not retrieved:
            return "I don't have enough relevant information in my documents to answer this question.", []

        # 3. Build context and call LLM
        context = self.build_context(retrieved)

        
        system_prompt = """You are a helpful technical assistant. 
        Answer the question based on the provided document context.
Use all relevant information from the context to give a complete answer.
Only reply 'INSUFFICIENT_CONTEXT' if the context contains absolutely zero relevant information.
If the context is partially relevant, use what's there and answer as fully as you can.
Do not mention the word 'Sources' or list citations in your text response."""

        user_prompt = f"Context:\n{context}\n\nQuestion: {user_query}\n\nAnswer:"

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1
        )

        answer_text = response.choices[0].message.content

        # Clean check to handle fallback cleanly
        if "insufficient_context" in answer_text.lower():
            answer_text = "I don't have enough information to answer this."
        sources = [f"{r['source']} (chunk {r['chunk_index']})" for r in retrieved]

        self.chat_history.append({"role": "user", "content": user_query})
        self.chat_history.append({"role": "assistant", "content": answer_text})

        return answer_text, sources