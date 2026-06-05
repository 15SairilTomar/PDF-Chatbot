from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

model = ChatMistralAI(model = "mistral-small")


embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(
    # persist_directory="chroma_db_ALL",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k": 4,
        "fetch_k": 10,
        "lambda_mult" : 0.5
    }

)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not found in the context, say:
"I could not find the answer in the document."

Also maintain conversational continuity.

"""
    ),
    ("human",
     """
Context: {context}
Question: {question}
""")
]

)

print("RAG System created.")
print("0 to exit")

while True:
    user_query = input("You : -----> ")
    if user_query == "0":
        break
    docs = retriever.invoke(user_query)

    context = "\n\n".join(
        [d.page_content for d in docs]
    )

    final_prompt = prompt.invoke({
        "context": context,
        "question": user_query
    }

    )

    response = model.invoke(final_prompt)
    print(f"\n AI: ---> {response.content}")