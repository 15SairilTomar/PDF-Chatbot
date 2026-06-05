from dotenv import load_dotenv
load_dotenv()
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.documents import Document
docs = [
    Document(page_content = "Python is a widely used programming language", metadata={"source": "AI_Book"}),
    Document(page_content = "Data Science is used to analyze data", metadata={"source": "DS_Book"})
]

embedding_model = HuggingFaceEmbeddings( model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorStore = Chroma.from_documents(
    documents= docs,
    embedding= embedding_model,
    persist_directory="chroma-db"
)
result = vectorStore.similarity_search("What is Python?")

for r in result:
    print(r.page_content)
    print(r.metadata)
retriver = vectorStore.as_retriever("What is Data Science used for?")