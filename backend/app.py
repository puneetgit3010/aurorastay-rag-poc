"""AuroraStay Policy Assistant - RAG backend (Flask)."""
import json
import os
import time

from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "rag_config.json")) as fh:
    CFG = json.load(fh)

# ---------- Load the embedding model and the serialized vector database ----------
embeddings = HuggingFaceEmbeddings(
    model_name=CFG["embedding_model"],
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectordb = FAISS.load_local(os.path.join(BASE_DIR, "vectordb"), embeddings,
                            allow_dangerous_deserialization=True)   # our own file, built in the notebook

# ---------- LLM client (key and endpoint come from Space secrets, never from files) ----------
llm_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_API_BASE"])


def retrieve(question, k):
    r = CFG["retriever"]
    if r["search_type"] == "mmr":
        return vectordb.max_marginal_relevance_search(question, k=k, fetch_k=max(r.get("fetch_k", 20), k),
                                                      lambda_mult=r.get("lambda_mult", 0.7))
    return vectordb.similarity_search(question, k=k)


def generate(question, docs):
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    messages = [
        {"role": "system", "content": CFG["system_prompt"]},
        {"role": "user", "content": CFG["user_template"].format(context=context, question=question)},
    ]
    out = llm_client.chat.completions.create(model=CFG["llm_model"], messages=messages,
                                             temperature=0.0, max_tokens=CFG["max_tokens"])
    return out.choices[0].message.content.strip()


app = Flask(__name__)


@app.get("/")
def health():
    return jsonify({"status": "ready", "service": "AuroraStay RAG backend",
                    "llm": CFG["llm_model"], "embedding_model": CFG["embedding_model"],
                    "retriever": CFG["retriever"], "chunks_indexed": vectordb.index.ntotal})


@app.post("/v1/answer")
def answer():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify({"error": "Field 'question' is required."}), 400
    k = max(1, min(int(payload.get("k", CFG["retriever"]["k"])), 10))

    t0 = time.time()
    docs = retrieve(question, k)
    text = generate(question, docs)
    return jsonify({
        "question": question,
        "answer": text,
        "sources": [{"chunk_id": d.metadata["chunk_id"], "document": d.metadata["doc_title"],
                     "policy_code": d.metadata["policy_code"], "section": d.metadata["section_title"],
                     "pages": d.metadata["pages"], "text": d.page_content} for d in docs],
        "latency_s": round(time.time() - t0, 2),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
