from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import system_prompt
import os


app = Flask(__name__)


# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")


# Validate API keys
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is missing")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing")


# Initialize HuggingFace embeddings
embeddings = download_hugging_face_embeddings()


# Load existing Pinecone index
index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)


# Initialize retriever
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# Initialize Google Gemini model
chatModel = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)


# Create prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)


# Create RAG chain
question_answer_chain = create_stuff_documents_chain(
    chatModel,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)


# Home route
@app.route("/")
def index():
    return render_template("chat.html")


# Health check route
@app.route("/health")
def health():
    return {"status": "healthy"}, 200


# Chat route
@app.route("/get", methods=["GET", "POST"])
def chat():
    try:
        msg = request.values.get("msg", "").strip()

        if not msg:
            return "Please enter a question.", 400

        response = rag_chain.invoke({"input": msg})

        return str(response["answer"])

    except Exception as e:
        app.logger.error(
            "Chat request failed: %s", type(e).__name__
        )

        return "Unable to process your request. Please try again.", 500


# Run Flask application
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )