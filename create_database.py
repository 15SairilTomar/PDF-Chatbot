# this file is used to load all the basic and common modules and libraries
# so that we do not need to load them again and again in every file 

# load pdf
# create chunks of pdf
# form embeddings
# store embeddings in vector database

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from dotenv import load_dotenv
load_dotenv()

data = PyPDFLoader("documents/mlnotes.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

embedding_models = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorStore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_models,
    # persist_directory="chroma_db_ALL"
)
