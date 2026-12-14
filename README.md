# Medical Chatbot — AI-Powered Medical Information Assistant

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Flask](https://img.shields.io/badge/Flask-Backend-black)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Gemini](https://img.shields.io/badge/Google-Gemini-blue)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_Database-purple)
![License](https://img.shields.io/badge/License-Apache_2.0-orange)

An AI-powered medical information chatbot built using **Retrieval-Augmented Generation (RAG)**, **Google Gemini**, **LangChain**, **Hugging Face embeddings**, **Pinecone**, and **Flask**. The application retrieves relevant passages from a medical encyclopedia and uses them to generate concise, context-aware answers through a web-based chat interface.

**Project status:** Functional RAG prototype intended for local development, learning and portfolio demonstration. No public deployment is currently maintained.

> **Medical disclaimer:** This project is for educational and informational purposes only. It is not clinically validated and must not be used as a substitute for professional medical advice, diagnosis or treatment. Do not submit confidential patient information.

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technical Configuration](#technical-configuration)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Environment Variables](#environment-variables)
- [Building the Vector Index](#building-the-vector-index)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Example Interaction](#example-interaction)
- [Research Notebook](#research-notebook)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [License](#license)
- [Author](#author)

## Project Overview

General-purpose language models may generate unsupported medical information. This project explores a retrieval-based approach in which a language model receives relevant reference passages before answering a question. The knowledge base is a 637-page PDF of the *Gale Encyclopedia of Medicine* (`data/Medical_book.pdf`).

The project demonstrates document ingestion, text preprocessing, semantic embeddings, vector indexing, similarity search, prompt engineering, LLM integration and full-stack Python application development. It uses an existing language model and does not train a new medical model.

## Key Features

- Medical question answering using retrieved reference passages.
- Semantic search using 384-dimensional sentence embeddings and cosine similarity.
- Google Gemini integration through LangChain.
- Context-constrained prompts that instruct the model to acknowledge insufficient information and keep answers concise.
- Responsive Bootstrap chat interface with message timestamps and avatars.
- Flask backend with chat and health-check endpoints, input validation and basic error handling.
- Persistent vector storage, allowing the application to reuse an existing index across sessions.
- Environment-based API key configuration and a reproducible research notebook.

## System Architecture

### Document ingestion and indexing (one-time workflow)

```mermaid
flowchart TD
    A[Medical reference PDF] --> B[PyPDFLoader and DirectoryLoader]
    B --> C[Metadata filtering]
    C --> D[Recursive text splitting]
    D --> E[Hugging Face sentence embeddings]
    E --> F[(Pinecone vector index)]
```

### Question answering (runtime workflow)

```mermaid
flowchart TD
    A[User / Chat interface] --> B[Flask backend]
    B --> C[Question embedding]
    C --> D[Pinecone similarity search]
    D --> E[Top 3 context chunks]
    E --> F[LangChain prompt and question]
    F --> G[Google Gemini]
    G --> H[Generated answer]
    H --> A
```

The application connects to the existing Pinecone index at startup. Each question is embedded using the same embedding model used during indexing. The retrieved passages and user question are passed to Gemini through the RAG chain. The generated answer is returned to the chat interface.

## Technical Configuration

| Parameter | Configuration |
|---|---|
| Knowledge base | Gale Encyclopedia of Medicine, 637 pages |
| Chunk size | 500 characters |
| Chunk overlap | 20 characters |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector dimensions | 384 |
| Index name | `medical-chatbot` |
| Similarity metric | Cosine |
| Pinecone configuration | Serverless, AWS `us-east-1` |
| Retrieval strategy | Similarity search |
| Retrieved chunks | 3 |
| Language model | Google Gemini Flash |
| Temperature | 0 |
| Answer length | Prompt requests a maximum of three sentences |
| Local application port | 8080 (configurable) |

## Technology Stack

| Technology / Library | Purpose |
|---|---|
| Python 3.10 | Core programming language |
| Flask 3.1.1 | Web server and API routes |
| LangChain 0.3.26 | RAG orchestration, chains and prompts |
| langchain-community 0.3.26 | Document loaders and embedding integration |
| langchain-pinecone 0.2.8 | Vector store integration |
| langchain-google-genai | Gemini integration; use the working version in requirements.txt |
| Sentence Transformers 4.1.0 | Local embedding generation |
| PyPDF 5.6.1 | PDF text extraction |
| python-dotenv 1.1.0 | Environment configuration |
| Pinecone | Persistent vector database |
| HTML5 / Jinja2 | Web templates |
| Bootstrap 4.1.1 / CSS | Responsive chat interface |
| JavaScript / jQuery | AJAX and dynamic message rendering |
| Font Awesome 5.5.0 | Interface icons |
| Jupyter Notebook | Research and experimentation |
| Gunicorn 23.0.0 | Optional WSGI server for Linux/macOS |
| Git / GitHub | Version control |

## Project Structure

```text
Medical-Chatbot/
├── app.py                  # Flask application and RAG pipeline
├── store_index.py          # One-time vector indexing script
├── setup.py                # Local package configuration
├── requirements.txt        # Python dependencies
├── template.sh             # Project scaffolding script
├── src/
│   ├── __init__.py
│   ├── helper.py           # PDF loading, splitting and embeddings
│   └── prompt.py           # Medical assistant system prompt
├── templates/
│   └── chat.html           # Chat interface
├── static/
│   └── style.css           # Interface styling
├── data/
│   └── Medical_book.pdf    # Medical reference material
├── research/
│   └── trials.ipynb        # RAG experimentation notebook
├── .env                    # Local secrets (never commit)
├── .gitignore
├── LICENSE
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 (the development environment used Python 3.10.22).
- Git and Conda or a Python virtual environment.
- Pinecone account and Google AI Studio API key.
- Internet access for downloading the embedding model and calling cloud APIs.
- CPU execution is supported; no GPU is required. Around 4 GB RAM or more is recommended for local development, with several GB of available disk space for dependencies and model caches.

### 1. Clone the repository

Copy the repository URL from GitHub's **Code** menu, then run:

```bash
git clone <repository-url>
cd Medical-Chatbot
```

### 2. Create a Conda environment

```bash
conda create -n medibot python=3.10 -y
conda activate medibot
```

Alternatively, use `python -m venv venv` and activate the environment for your operating system.

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The `-e .` entry installs the project in editable mode using `setup.py`. Keep dependency versions consistent with the tested environment. Gunicorn is optional for local Windows execution.

## Environment Variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
GOOGLE_API_KEY=your_google_gemini_api_key
PORT=8080
```

| Variable | Purpose |
|---|---|
| `PINECONE_API_KEY` | Authenticate with the vector database |
| `GOOGLE_API_KEY` | Authenticate with Gemini |
| `PORT` | Optional local server port |

Obtain keys from [Pinecone](https://app.pinecone.io/) and [Google AI Studio](https://aistudio.google.com/apikey). Free-tier availability and quotas depend on the providers. Never commit real keys; ensure `.env` is excluded by `.gitignore`.

## Building the Vector Index

Place an authorized copy of the medical reference PDF in `data/`. Before running the indexing script, ensure it only requires the Pinecone key and local Hugging Face embeddings; remove any obsolete API-key initialization from the script if present.

```bash
python store_index.py
```

The indexing workflow loads the PDF, retains source metadata, splits text into overlapping chunks, generates embeddings and uploads them to the `medical-chatbot` index. Wait until the index is ready and verify the vector count after ingestion.

**Run ingestion only when necessary.** Repeated uploads without stable vector IDs may create duplicate records. Normal application startup should reconnect using `PineconeVectorStore.from_existing_index()` rather than upload documents again. Keep the index name, embedding model and vector dimensions consistent between indexing and retrieval.

## Running the Application

From the project root, with the environment activated:

```bash
python app.py
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser. The app uses the configured `PORT` if provided.

For optional WSGI execution on Linux/macOS:

```bash
gunicorn --bind 127.0.0.1:8080 --workers 1 --timeout 180 app:app
```

The project is intended for local execution; public hosting is not required. Loading PyTorch and the embedding model may exceed memory limits on small cloud instances.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Renders the chat interface |
| GET | `/health` | Returns health status as JSON |
| GET / POST | `/get` | Accepts the `msg` parameter and returns answer text |

The chat endpoint returns HTTP 400 for empty input and HTTP 500 when request processing fails. Use POST for chat requests to avoid placing questions in URLs.

```bash
curl -X POST http://localhost:8080/get --data-urlencode "msg=What is acne?"
```

## Example Interaction

**Question:** What is acne?

**Observed prototype response:**

> Acne, medically known as acne vulgaris, is a common skin disease in which the sebaceous glands become inflamed. It is characterized by pimples on the face, chest, and back. This condition occurs when the pores of the skin become clogged with oil, dead skin cells, and bacteria.

This example demonstrates successful answer generation, not clinical validation or proof of source grounding. Responses may vary. Other useful test questions include symptoms of diabetes, causes of asthma, and unrelated questions to evaluate refusal behavior.

## Research Notebook

`research/trials.ipynb` documents the experimental workflow: PDF extraction, metadata filtering, chunk generation, embedding dimensions, index creation, retrieval inspection, prompt construction and Gemini RAG testing.

After restarting the kernel, rerun initialization cells and reconnect to the existing vector index. Skip ingestion cells unless rebuilding the knowledge base intentionally.

## Limitations and Future Improvements

### Current limitations

- Answers depend on the quality, relevance and currency of the reference material.
- PDF headers, footers and duplicate chunks can reduce retrieval quality.
- The system prompt encourages grounded responses but cannot guarantee factual accuracy.
- Hosted APIs require internet access and are subject to rate limits, quotas and latency.
- Local embeddings require memory and disk space.
- The prototype has not undergone clinical validation, comprehensive evaluation or production security testing.

### Planned improvements

- Clean PDF headers and footers; deduplicate chunks and use deterministic vector IDs.
- Preserve page-level metadata and display source citations with answers.
- Evaluate retrieval relevance, answer faithfulness, refusal behavior and response latency using a curated test set.
- Explore hybrid search, reranking and alternative chunking strategies.
- Add automated tests, request limits, privacy safeguards and medical safety handling.
- Improve the interface and document reproducible performance benchmarks.

## License

The project code is licensed under the **Apache License 2.0**; see [LICENSE](LICENSE). Third-party models, libraries and medical reference materials retain their respective licenses and copyright restrictions. Only redistribute the reference PDF if you have permission to do so.

## Author

**Rohit Jha**

- Email: rohit1604jha@gmail.com

---

If you find this project useful, consider starring the repository on GitHub.
