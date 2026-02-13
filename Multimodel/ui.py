import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import os
from data_processor import DataProcessor
from rag_pipeline import RAGPipeline
import threading

class PlayerRAGApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Synthetic Player Data RAG System")
        self.root.geometry("1000x700")

        self.data_processor = DataProcessor()
        self.rag_pipeline = RAGPipeline()
        self.all_dataframes = []
        self.processed_docs = []

        self.setup_ui()

    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(expand=True, fill="both", padx=10, pady=10)

        # Tab 1: Upload & Preview
        self.tab_upload = tk.Frame(self.notebook, bg="#fffee0") # Light yellow
        self.notebook.add(self.tab_upload, text="Upload & Preview")
        self.setup_upload_tab()

        # Tab 2: Settings
        self.tab_settings = tk.Frame(self.notebook)
        self.notebook.add(self.tab_settings, text="Settings")
        self.setup_settings_tab()

        # Tab 3: Query
        self.tab_query = tk.Frame(self.notebook)
        self.notebook.add(self.tab_query, text="Query")
        self.setup_query_tab()

    def setup_upload_tab(self):
        # Header
        lbl = tk.Label(self.tab_upload, text="Dataset Management", font=("Arial", 16, "bold"), bg="#fffee0")
        lbl.pack(pady=10)

        # Mode Selection
        mode_frame = tk.Frame(self.tab_upload, bg="#fffee0")
        mode_frame.pack(pady=5)
        tk.Label(mode_frame, text="Select Process Mode:", bg="#fffee0").pack(side="left", padx=5)
        self.data_mode_var = tk.StringVar(value="Tabular")
        self.mode_dropdown = ttk.Combobox(mode_frame, textvariable=self.data_mode_var, values=["Tabular", "Generic Document"])
        self.mode_dropdown.pack(side="left", padx=5)

        btn_frame = tk.Frame(self.tab_upload, bg="#fffee0")
        btn_frame.pack(pady=5)

        tk.Button(btn_frame, text="Upload File", command=self.upload_file, width=15).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Merge Datasets", command=self.merge_datasets, width=15).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Clear All", command=self.clear_data, width=15).grid(row=0, column=2, padx=5)

        self.status_label = tk.Label(self.tab_upload, text="No files loaded.", bg="#fffee0", fg="blue")
        self.status_label.pack()

        # Table Preview
        table_frame = tk.Frame(self.tab_upload)
        table_frame.pack(expand=True, fill="both", padx=10, pady=10)

        self.tree = ttk.Treeview(table_frame, show="headings")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        table_frame.grid_columnconfigure(0, weight=1)
        table_frame.grid_rowconfigure(0, weight=1)

        # Conversion Section
        conv_frame = tk.Frame(self.tab_upload, bg="#fffee0")
        conv_frame.pack(pady=10)

        self.btn_convert = tk.Button(conv_frame, text="Convert to Natural Language Docs", 
                                    command=self.convert_to_docs, state="disabled", bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_convert.pack(pady=5)

        self.progress = ttk.Progressbar(self.tab_upload, orient="horizontal", length=400, mode="determinate")
        self.progress.pack(pady=5)

    def setup_query_tab(self):
        # Input Panel
        input_panel = tk.Frame(self.tab_query, bg="#e0f0ff", pady=20) # Light blue
        input_panel.pack(fill="x")

        tk.Label(input_panel, text="Ask about players:", bg="#e0f0ff", font=("Arial", 12)).pack(side="left", padx=20)
        self.query_entry = tk.Entry(input_panel, font=("Arial", 12))
        self.query_entry.pack(side="left", fill="x", expand=True, padx=10)
        self.query_entry.bind("<Return>", lambda e: self.run_query())

        tk.Button(input_panel, text="🔍 Search", command=self.run_query, bg="#2196F3", fg="white").pack(side="left", padx=20)

        # Results Panel
        results_panel = tk.Frame(self.tab_query, bg="#e8f5e9", pady=10) # Light green
        results_panel.pack(expand=True, fill="both")

        tk.Label(results_panel, text="Generated Answer", font=("Arial", 12, "bold"), bg="#e8f5e9").pack(anchor="w", padx=20)
        self.answer_text = tk.Text(results_panel, height=6, font=("Arial", 11), wrap="word")
        self.answer_text.pack(fill="x", padx=20, pady=5)

        tk.Label(results_panel, text="Retrieved Source Documents", font=("Arial", 12, "bold"), bg="#e8f5e9").pack(anchor="w", padx=20, pady=(10, 0))
        
        doc_scroll_frame = tk.Frame(results_panel, bg="#e8f5e9")
        doc_scroll_frame.pack(expand=True, fill="both", padx=20, pady=5)

        self.docs_text = tk.Text(doc_scroll_frame, font=("Arial", 10), wrap="word", bg="#f9f9f9")
        doc_vsb = ttk.Scrollbar(doc_scroll_frame, orient="vertical", command=self.docs_text.yview)
        self.docs_text.configure(yscrollcommand=doc_vsb.set)
        
        self.docs_text.pack(side="left", expand=True, fill="both")
        doc_vsb.pack(side="right", fill="y")

    def setup_settings_tab(self):
        container = tk.Frame(self.tab_settings, padx=50, pady=50)
        container.pack()

        tk.Label(container, text="Retrieval Settings", font=("Arial", 14, "bold")).grid(row=0, column=0, columnspan=2, pady=10)

        tk.Label(container, text="RAG Type:").grid(row=1, column=0, sticky="w", pady=5)
        self.rag_type_var = tk.StringVar(value="Sparse")
        rag_dropdown = ttk.Combobox(container, textvariable=self.rag_type_var, values=["Sparse", "Dense", "Hybrid"])
        rag_dropdown.grid(row=1, column=1, sticky="w", pady=5)
        rag_dropdown.bind("<<ComboboxSelected>>", self.on_rag_type_change)

        tk.Label(container, text="Include Derived Features:").grid(row=2, column=0, sticky="w", pady=5)
        self.derived_var = tk.BooleanVar(value=True)
        tk.Checkbutton(container, variable=self.derived_var).grid(row=2, column=1, sticky="w", pady=5)

        tk.Label(container, text="Top N Documents:").grid(row=3, column=0, sticky="w", pady=5)
        self.top_n_var = tk.IntVar(value=3)
        tk.Spinbox(container, from_=1, to=10, textvariable=self.top_n_var, width=5).grid(row=3, column=1, sticky="w", pady=5)

    def upload_file(self):
        file_path = filedialog.askopenfilename(filetypes=[
            ("Tabular Files", "*.csv *.xlsx *.xls *.txt"),
            ("Documents", "*.pdf *.docx"),
            ("All Files", "*.*")
        ])
        if not file_path:
            return

        try:
            df = self.data_processor.read_file(file_path)
            missing_cols = self.data_processor.validate_data(df)
            
            if self.data_mode_var.get() == "Tabular" and missing_cols:
                ans = messagebox.askyesno("Missing Columns", 
                    f"Warning: Columns {missing_cols} are missing. Row-to-text conversion will use raw format. Continue?")
                if not ans: return

            self.all_dataframes.append(df)
            self.display_preview(df)
            self.status_label.config(text=f"Loaded: {os.path.basename(file_path)}", fg="green")
            self.btn_convert.config(state="normal")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file: {e}")

    def display_preview(self, df):
        # Clear existing
        for item in self.tree.get_children():
            self.tree.delete(item)

        # Update columns
        preview_df = df.head(10)
        if self.derived_var.get():
            preview_df = self.data_processor.add_derived_features(preview_df)

        self.tree["columns"] = list(preview_df.columns)
        for col in preview_df.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, anchor="center")

        for _, row in preview_df.iterrows():
            self.tree.insert("", "end", values=list(row))

    def merge_datasets(self):
        if len(self.all_dataframes) < 2:
            messagebox.showinfo("Merge", "Not enough datasets to merge. Upload more files.")
            return
        
        merged = self.data_processor.merge_datasets(self.all_dataframes)
        self.all_dataframes = [merged]
        self.display_preview(merged)
        self.status_label.config(text=f"Merged {len(self.all_dataframes)} datasets.", fg="green")

    def clear_data(self):
        self.all_dataframes = []
        self.processed_docs = []
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.status_label.config(text="Data cleared.", fg="blue")
        self.btn_convert.config(state="disabled")

    def convert_to_docs(self):
        if not self.all_dataframes:
            return
        
        def task():
            self.btn_convert.config(state="disabled")
            self.progress["value"] = 20
            self.root.update_idletasks()

            df = self.data_processor.merge_datasets(self.all_dataframes)
            if self.derived_var.get():
                df = self.data_processor.add_derived_features(df)
            
            self.progress["value"] = 50
            self.root.update_idletasks()

            mode = "Tabular" if self.data_mode_var.get() == "Tabular" else "Generic"
            self.processed_docs = self.data_processor.convert_to_documents(
                df, 
                include_derived=self.derived_var.get(),
                mode=mode
            )
            
            self.progress["value"] = 80
            self.root.update_idletasks()

            self.rag_pipeline.ingest_documents(self.processed_docs)
            
            self.progress["value"] = 100
            self.root.update_idletasks()
            
            messagebox.showinfo("Success", f"Converted {len(self.processed_docs)} documents and updated RAG engine.")
            self.status_label.config(text=f"RAG Engine Ready ({len(self.processed_docs)} docs)", fg="green")
            self.btn_convert.config(state="normal")

        threading.Thread(target=task).start()

    def on_rag_type_change(self, event):
        self.rag_pipeline.update_retrieval_type(self.rag_type_var.get())

    def run_query(self):
        query = self.query_entry.get()
        if not query:
            return
        
        if not self.processed_docs:
            messagebox.showwarning("Warning", "Please convert documents first!")
            return

        self.answer_text.delete("1.0", tk.END)
        self.answer_text.insert(tk.END, "Processing query...")
        self.docs_text.delete("1.0", tk.END)

        def task():
            try:
                answer, docs = self.rag_pipeline.generate_answer(query, top_n=self.top_n_var.get())
                
                self.root.after(0, lambda: self.update_query_results(answer, docs))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Query Error", str(e)))

        threading.Thread(target=task).start()

    def update_query_results(self, answer, docs):
        self.answer_text.delete("1.0", tk.END)
        self.answer_text.insert(tk.END, answer)

        self.docs_text.delete("1.0", tk.END)
        if not docs:
            self.docs_text.insert(tk.END, "No relevant documents found.")
        else:
            for i, doc in enumerate(docs):
                self.docs_text.insert(tk.END, f"[{i+1}] {doc}\n\n")

if __name__ == "__main__":
    root = tk.Tk()
    app = PlayerRAGApp(root)
    root.mainloop()
