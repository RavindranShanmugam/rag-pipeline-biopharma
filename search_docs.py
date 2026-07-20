from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

question = input("Ask a question: ")

results = db.similarity_search(
    question,
    k=3
)

print("\n--- RESULTS ---\n")

for doc in results:
    print(doc.page_content[:500])
    print("\n------------------\n")