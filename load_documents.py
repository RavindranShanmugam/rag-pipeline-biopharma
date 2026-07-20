print("Starting...")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("Imports loaded")

loader = PyPDFLoader("docs/Training_Notes.pdf")

print("PDF found")

documents = loader.load()

print(f"Pages loaded: {len(documents)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Loaded {len(chunks)} chunks")
