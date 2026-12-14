import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"


def embed(text):
    r = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": text},
    )
    r.raise_for_status()
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


docs_dir = Path(__file__).parent / "docs"
chunks = []
for file in docs_dir.glob("*.md"):
    chunks.extend(
        p.strip()
        for p in file.read_text(encoding="utf-8").split("\n\n")
        if p.strip()
    )

if not chunks:
    raise FileNotFoundError(f"No Markdown files with text found in {docs_dir}")

chunk_vectors = embed(chunks)
print("Embedded", len(chunks), "chunks")


def retrieve(qestion, k=3):
    q= embed([qestion])[0]
    scores= chunk_vectors @ q /(np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
   
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]

while True:
    question = input("Enter your question (or 'exit' to quit): ")
    if question.lower() == "exit":
        break

    relevant_chunks = retrieve(question)
    context = "\n\n".join(relevant_chunks)
    prompt = f"""Answer the question using only the context below. If the answer is not contained within the context, say "I don't know."
    context: {context}
    question: {question}"""
    print("\n"+"Answer:", ask_llm(prompt)+"\n")
    
