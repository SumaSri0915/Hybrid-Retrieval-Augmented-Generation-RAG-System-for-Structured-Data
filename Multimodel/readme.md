# Synthetic Player Data RAG System

A desktop application built with Python and Tkinter that allows users to upload player statistics, convert them into natural language documents, and query them using a Retrieval-Augmented Generation (RAG) pipeline with a local LLM.

## Features
- **File Upload**: Supports CSV, Excel, TXT, PDF, and Word documents.
- **Data Preview**: View first 10 rows of uploaded data with optional derived features (Win Rate, Total Matches).
- **Tabular to Text**: Converts structured player rows into descriptive sentences.
- **Multi-Retriever Support**: Choose between Sparse (TF-IDF), Dense (Sentence Embeddings), or Hybrid retrieval.
- **Local RAG**: Generates answers using `FLAN-T5-small` based on retrieved context.
- **Responsive UI**: 3-tab layout for management, querying, and settings.

## Installation

1.  **Clone or download** this repository.
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: Depending on your system, you may need to install `torch` separately if you want GPU support, but the system defaults to CPU for efficiency.*

## How to Use

1.  **Run the application**:
    ```bash
    python main.py
    ```
2.  **Tab 1: Upload & Preview**
    - Click **Upload File** to select your player data (e.g., `sample_players.csv`).
    - Click **Convert to Natural Language Docs** to process the data and index it for RAG.
3.  **Tab 2: Query**
    - Type a question like "Who is the top forward in team Red?" or "How many wins does Bob have?".
    - Click **Search** to get a generated answer and see the source documents.
4.  **Tab 3: Settings**
    - Change the **RAG Type** (Sparse, Dense, or Hybrid).
    - Toggle **Derived Features** inclusion.
    - Adjust **Top N** documents retrieved.

## System Components
- `main.py`: Entry point.
- `ui.py`: Tkinter interface logic.
- `data_processor.py`: Data cleaning, merging, and text conversion.
- `retriever.py`: Sparse and Dense retrieval engines.
- `rag_pipeline.py`: Integration with local LLM (HuggingFace).

## Requirements
- Python 3.8+
- Pandas, Scikit-learn, Sentence-Transformers, Transformers, Torch, PyPDF2, python-docx, openpyxl, Tkinter.
