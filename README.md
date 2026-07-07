# Potens RAG Policy Hub

Potens RAG Policy Hub is a document question-answering app built with FastAPI, Streamlit, Gemini, and ChromaDB. It ingests PDF policy documents, answers questions with citations, and can compare documents for contradictions.

<img width="1920" height="1200" alt="image" src="https://github.com/user-attachments/assets/9eee0ba5-8bfc-492e-b77d-6dfb3759693b" />


## Features

- Ask policy questions with citations
- Compare two documents for conflicts on a topic
- Ingest PDF files from `data/documents`
- Store embeddings locally in ChromaDB
- Review low-confidence answers before logging them

## Project Structure

- `app/` - FastAPI backend, RAG logic, Gemini integration, and helpers
- `ui/` - Streamlit frontend
- `data/documents/` - PDF files to ingest
- `data/chroma_db/` - Local ChromaDB persistence
- `tests/` - Evaluation assets and retrieval checks

## Prerequisites

- Python 3.10 or newer
- A Gemini API key
- Git

## Clone the Repository

```bash
git clone <your-repo-url>
cd potens
```

## Working Steps

Step 1. Create and activate a virtual environment.

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Step 2. Create the `.env` file and add your Gemini API key.

```powershell
Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Step 3. Install the dependencies.

```bash
pip install -r requirements.txt
```

Step 4. Start the FastAPI backend.

```bash
uvicorn app.api.main:app --reload
```

Step 5. Start the Streamlit frontend in a second terminal.

```bash
streamlit run ui/streamlit_app.py
```

Step 6. Open the Streamlit URL and use the UI.

Step 7. Click **Ingest / Re-index PDFs** if you add new PDFs to `data/documents/`.

## Create and Activate a Virtual Environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you use Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

## Configure Environment Variables

Create a `.env` file in the project root by copying the example file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

Optional verification:

```bash
pip list
```

If you update dependencies later, regenerate the lock-style list with:

```bash
pip freeze > requirements.txt
```

## Run the Backend

Start the FastAPI server:

```bash
uvicorn app.api.main:app --reload
```

The API runs at `http://127.0.0.1:8000`.

## Run the Frontend

In a second terminal, start Streamlit:

```bash
streamlit run ui/streamlit_app.py
```

The UI usually opens at `http://localhost:8501`.

## Add Documents

Place PDF files in `data/documents/`, then click **Ingest / Re-index PDFs** in the sidebar. The indexed documents will appear in the sidebar after ingestion.

## How the App Works

1. PDFs are parsed and chunked into overlapping passages.
2. ChromaDB stores the chunks and embeddings locally.
3. Questions are retrieved against the indexed passages.
4. Gemini produces grounded answers using only the retrieved context.
5. Citations show the source file, page number, and supporting snippet.

