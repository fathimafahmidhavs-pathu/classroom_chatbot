


from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings

BASE_DIR = Path(__file__).resolve().parent
FILES = {
    "Class A": BASE_DIR / "class_a.csv",
    "Class B": BASE_DIR / "class_b.csv",
}

student_texts = []
class_counts = {}
for class_name, file_path in FILES.items():
    dataframe = pd.read_csv(file_path)
    class_counts[class_name] = len(dataframe)

    for _, row in dataframe.iterrows():
        details = ", ".join(f"{column}: {row[column]}" for column in dataframe.columns)
        student_texts.append(f"{class_name} student - {details}")

app = Flask(__name__)


@lru_cache(maxsize=1)
def get_chat_components():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    store = InMemoryVectorStore.from_texts(student_texts, embedding=embeddings)
    llm = ChatOllama(model="llama3.2", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        """You are a college assistant.
Answer only from the student data below.
If the answer is not in the data, say you don't know.

Student data:
{context}

Question: {question}"""
    )
    return store, prompt | llm | StrOutputParser()


@app.get("/")
def index():
    return render_template(
        "index.html",
        total_students=sum(class_counts.values()),
        class_counts=class_counts,
    )


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True)
    message = payload.get("message", "") if isinstance(payload, dict) else ""
    if not isinstance(message, str) or not message.strip():
        return jsonify(error="Enter a message to get started."), 400
    if len(message) > 1000:
        return jsonify(error="Messages must be 1,000 characters or fewer."), 400

    try:
        store, chain = get_chat_components()
        matches = store.similarity_search(message.strip(), k=5)
        context = "\n".join(document.page_content for document in matches)
        answer = chain.invoke({"context": context, "question": message.strip()})
    except Exception:
        app.logger.exception("Student assistant request failed")
        return jsonify(error="The assistant is unavailable. Check that Ollama is running and the required models are installed."), 503

    return jsonify(answer=answer)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
