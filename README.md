🧠 Synthetic Player Data RAG System

A desktop-based Retrieval-Augmented Generation (RAG) application that converts structured tabular player data into row-wise natural language documents and enables semantic querying using Sparse, Dense, or Hybrid retrieval strategies with a local LLM.

Runs fully offline on your system.

🚀 Features

Upload CSV, Excel, TXT, PDF, or Word files

Data preview with column validation

Optional derived features (Win Rate, Total Matches)

Row-wise document generation

Sparse (TF-IDF), Dense (Embeddings), and Hybrid retrieval

Local LLM for context-aware answer generation

Tkinter-based interactive desktop UI

🏗️ Architecture

main.py – Entry point

ui.py – Tkinter GUIdata_processor.py – Data extraction & document generation

retriever.py – TF-IDF retrieval

rag_pipeline.py – RAG integration (Sparse/Dense/Hybrid)

▶️ Run
pip install -r requirements.txt

python main.py
