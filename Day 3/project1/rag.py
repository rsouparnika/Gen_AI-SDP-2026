import numpy as np
import os

# -----------------------------
# 1. Load Text File
# -----------------------------
def load_documents(file_path):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found!")
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    documents = text.split("\n\n")
    return [doc.strip() for doc in documents if doc.strip()]

# -----------------------------
# 2. Simple Keyword Matching Retrieval
# -----------------------------
def retrieve(query, documents, top_k=2):
    scores = []
    query_words = query.lower().split()
    for doc in documents:
        score = 0
        for word in query_words:
            if word in doc.lower():
                score += 1
        scores.append(score)
    if not scores:
        return []
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [documents[i] for i in top_indices]

# -----------------------------
# 3. Generate Answer (Offline)
# -----------------------------
def generate_answer(query, context_docs):
    if not context_docs:
        return "Answer: No relevant information found."
    # Return only the top matching document
    return f"Answer:\n{context_docs[0]}"

# -----------------------------
# 4. Main Pipeline
# -----------------------------
def rag_pipeline(query, top_k=2):
    documents = load_documents("data.txt")
    retrieved_docs = retrieve(query, documents, top_k=top_k)
    answer = generate_answer(query, retrieved_docs)
    return answer

# -----------------------------
# 5. Run Example
# -----------------------------
if __name__ == "__main__":
    question = input("Ask a question: ")
    top_k = 2
    response = rag_pipeline(question, top_k=top_k)
    print("\n" + response)