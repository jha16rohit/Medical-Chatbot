# Medical Chatbot

A **RAG (Retrieval-Augmented Generation) based Medical Chatbot** built with **Flask** and **LangChain**. It answers medical questions by retrieving relevant passages from a medical encyclopedia (PDF) stored as vector embeddings in **Pinecone**, then generating a concise answer using **Google Gemini**.

> **Disclaimer:** This chatbot is for educational and informational purposes only. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [Features](#features)
- [How It Works](#how-it-works)
- [Tech Stack & Libraries Used](#tech-stack--libraries-used)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup & Installation](#setup--installation)
- [Environment Variables](#environment-variables)
- [Building the Vector Index](#building-the-vector-index)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Deployment](#deployment)
- [Research Notebook](#research-notebook)
- [License](#license)
- [Author](#author)

---

## What This Project Does

- Loads a medical reference book (`data/Medical_book.pdf` — the *Gale Encyclopedia of Medicine*, 637 pages) using LangChain document loaders.
- Cleans document metadata and splits the text into overlapping chunks (500 characters, 20 overlap).
- Converts each chunk into a 384-dimensional vector using the HuggingFace `all-MiniLM-L6-v2` sentence-transformer model.
- Stores and indexes those vectors in a **Pinecone** serverless vector database.
- On each user question, retrieves the top 3 most similar chunks and passes them as context to **Google Gemini**, which generates a short, concise answer (max 3 sentences).
- Serves a chat UI through a **Flask** web application with a responsive Bootstrap-based interface.

## Features

- 🩺 Medical question answering grounded in a real medical encyclopedia (RAG).
- 🔎 Semantic search over the knowledge base using Pinecone cosine similarity.
- 🤖 Google Gemini LLM with a strict "answer only from context" system prompt.
- 💬 Chat-style web UI (Bootstrap 4 + jQuery) with message timestamps and avatars.
- ⚡ Flask backend with a `/get` chat endpoint and a `/health` health-check endpoint.
- 🔐 API keys loaded securely from a `.env` file (not committed to git).
- 🚀 Production-ready setup with Gunicorn (deployed on Render).

## How It Works

```
User Question
     │
     ▼
Flask  /get  endpoint
     │
     ▼
Retriever (Pinecone, top-k = 3, cosine similarity)
     │
     ▼
Retrieved context chunks  ──►  ChatPromptTemplate (system prompt + context + question)
     │
     ▼
Google Gemini (temperature = 0)
     │
     ▼
Concise answer returned to the chat UI
```

**Indexing pipeline (run once):**

```
PDF (data/Medical_book.pdf)
     │  PyPDFLoader + DirectoryLoader
     ▼
Metadata cleanup (keep only "source")
     │  RecursiveCharacterTextSplitter (chunk 500 / overlap 20)
     ▼
HuggingFace embeddings (all-MiniLM-L6-v2, 384 dims)
     │
     ▼
Pinecone index "medical-chatbot" (384 dims, cosine, AWS us-east-1 serverless)
```

## Tech Stack & Libraries Used

### Backend / AI

| Library | Version | Purpose |
|---|---|---|
| `langchain` | 0.3.26 | Core framework for chains, prompts, and RAG orchestration |
| `langchain-community` | 0.3.26 | PDF loaders, text splitters, HuggingFace embeddings integration |
| `langchain-pinecone` | 0.2.8 | Pinecone vector store integration (`PineconeVectorStore`) |
| `langchain-google-genai` | 2.1.5 | Google Gemini chat model integration (`ChatGoogleGenerativeAI`) |
| `langchain-openai` | 0.3.24 | OpenAI integration (kept as a dependency/alternative LLM) |
| `sentence-transformers` | 4.1.0 | Local embedding model `all-MiniLM-L6-v2` (384 dims) |
| `pinecone` | via `langchain-pinecone` | Pinecone Python client (`Pinecone`, `ServerlessSpec`) |
| `pypdf` | 5.6.1 | PDF parsing for `PyPDFLoader` |
| `python-dotenv` | 1.1.0 | Loads API keys from `.env` |

### Web / Server

| Library | Version | Purpose |
|---|---|---|
| `flask` | 3.1.1 | Web application server and routing |
| `gunicorn` | 23.0.0 | Production WSGI server (used in deployment) |

### Frontend

| Technology | Purpose |
|---|---|
| HTML5 / Jinja2 templates | Chat page (`templates/chat.html`) |
| Bootstrap 4.1.1 | Responsive chat card layout |
| jQuery 3.2.1 / 3.3.1 | AJAX requests to `/get` and dynamic message rendering |
| Font Awesome 5.5.0 | Send button and UI icons |
| Custom CSS (`static/style.css`) | Chat bubbles, timestamps, avatars, gradient background |

### Tooling / Other

- **Jupyter Notebook** (`research/trials.ipynb`) — used for experimentation with PDF loading, chunking, embeddings, Pinecone, and the RAG chain.
- **setuptools** (`setup.py`) — installs the project as a local package (`-e .`).
- **Git / GitHub** — version control.

## Project Structure

```
Medical-Chatbot/
│
├── app.py                     # Flask app: loads Pinecone index, builds RAG chain, serves chat UI
├── store_index.py             # One-time script: PDF → chunks → embeddings → Pinecone index
├── setup.py                   # Package setup (medical_chatbot v0.1.0)
├── requirements.txt           # Python dependencies
├── template.sh                # Helper script to scaffold the project folders/files
│
├── src/
│   ├── __init__.py
│   ├── helper.py              # PDF loading, metadata filtering, text splitting, embeddings
│   └── prompt.py              # System prompt for the medical assistant
│
├── templates/
│   └── chat.html              # Chat UI (Bootstrap + jQuery + AJAX)
│
├── static/
│   └── style.css              # Chat interface styling
│
├── data/
│   └── Medical_book.pdf       # Knowledge base (Gale Encyclopedia of Medicine)
│
├── research/
│   └── trials.ipynb           # Experimentation notebook (end-to-end RAG pipeline)
│
├── .env                       # API keys (NOT committed — see .gitignore)
├── .gitignore
├── LICENSE                    # Apache License 2.0
└── README.md
```

## Requirements

### Software

- **Python 3.10+** (the project was developed/run with Python 3.10)
- **pip** and **venv** (or conda)
- **Git** (optional, for cloning)
- A **Pinecone account** (free tier works) — [pinecone.io](https://www.pinecone.io/)
- A **Google AI Studio API key** for Gemini — [aistudio.google.com](https://aistudio.google.com/)
- Internet connection (to download the embedding model on first run and to call Pinecone/Gemini APIs)
- ~500 MB free disk space (dependencies + the 637-page PDF + downloaded embedding model)

### API Keys

| Key | Required | Used In | Purpose |
|---|---|---|---|
| `PINECONE_API_KEY` | ✅ Yes | `app.py`, `store_index.py` | Create/access the Pinecone vector index |
| `GOOGLE_API_KEY` | ✅ Yes | `app.py` | Authenticate Google Gemini LLM |
| `OPENAI_API_KEY` | ⚠️ Only for `store_index.py` | `store_index.py`, notebook | Present in the indexing script; not used by the Flask app at runtime |

### Hardware

- No GPU required — embeddings run on CPU (the model is small, ~80 MB).
- Minimum ~4 GB RAM recommended.

## Setup & Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/Medical-Chatbot.git
   cd Medical-Chatbot
   ```

2. **Create and activate a virtual environment**

   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   This also installs the project itself in editable mode (`-e .`) via `setup.py`.

4. **Create the `.env` file** in the project root (see [Environment Variables](#environment-variables)).

## Environment Variables

Create a file named `.env` in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
GOOGLE_API_KEY=your_google_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here   # only needed by store_index.py
```

> ⚠️ `.env` is listed in `.gitignore` — never commit real API keys.

Optional:

```env
PORT=8080   # defaults to 8080 if not set
```

## Building the Vector Index

Run this **once** (or whenever you change the source PDF) to populate Pinecone:

```bash
python store_index.py
```

What it does:

1. Loads all PDFs from `data/` (`Medical_book.pdf`).
2. Strips metadata down to `source` only.
3. Splits text into chunks of **500 characters** with **20 characters overlap**.
4. Downloads/loads `sentence-transformers/all-MiniLM-L6-v2` embeddings (384 dims).
5. Creates the Pinecone index `medical-chatbot` if it doesn't exist:
   - Dimension: **384**
   - Metric: **cosine**
   - Spec: **Serverless (AWS, us-east-1)**
6. Embeds all chunks and upserts them into the index.

> Note: The index name is hard-coded as `medical-chatbot` in both `store_index.py` and `app.py` — keep them in sync if you rename it.

## Running the Application

### Development

```bash
python app.py
```

The app starts on `http://localhost:8080` (or the port set via `PORT`).

### Production (Gunicorn)

```bash
gunicorn app:app
```

Open the chat UI in your browser and start asking medical questions, e.g.:
- *"What is acne?"*
- *"What is Acromegaly and gigantism?"*

## API Endpoints

| Method | Route | Description | Response |
|---|---|---|---|
| `GET` | `/` | Chat UI page | HTML (`templates/chat.html`) |
| `GET` | `/health` | Health check | `{"status": "healthy"}` with HTTP 200 |
| `GET`/`POST` | `/get` | Ask the chatbot a question (`msg` parameter) | Answer text, `400` if empty, `500` on error |

**Example:**

```bash
curl "http://localhost:8080/get?msg=What%20is%20acne%3F"
```

## Deployment

The project includes Gunicorn and is configured for deployment on **Render** (commits: *"Configure flask application for render"*, *"Fix missing Gemini dependency for Render"*).

General steps:

1. Push the repository to GitHub.
2. Create a new **Web Service** on [Render](https://render.com/).
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`
5. Add environment variables `PINECONE_API_KEY` and `GOOGLE_API_KEY` in the Render dashboard.
6. Deploy — the app binds to `0.0.0.0` and uses the platform-provided `PORT`.

## Research Notebook

`research/trials.ipynb` contains the full experimentation workflow that the production code was derived from:

- Loading and inspecting the PDF documents
- Metadata filtering
- Text chunking and chunk counts
- Generating embeddings and checking vector dimensions (384)
- Creating and inspecting the Pinecone index
- Testing the retriever (`k = 3`)
- Building and testing the Gemini RAG chain end-to-end

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

## Author

**Rohit Jha**
- Email: rohit1604jha@gmail.com

---

⭐ If you found this project useful, consider giving it a star on GitHub!
