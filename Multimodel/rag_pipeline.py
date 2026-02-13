from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
from retriever import Retriever

class RAGPipeline:
    def __init__(self, retrieval_type="Sparse"):
        self.retriever = Retriever(retrieval_type=retrieval_type)
        self.model = None
        self.tokenizer = None
        self.model_name = "google/flan-t5-small" # Efficient local LLM

    def _load_model(self):
        if self.model is None:
            # Using Auto classes instead of pipeline task strings which can be version-dependent
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def update_retrieval_type(self, retrieval_type):
        self.retriever.retrieval_type = retrieval_type

    def ingest_documents(self, documents):
        self.retriever.fit(documents)

    def generate_answer(self, query, top_n=3):
        self._load_model()
        
        context_docs = self.retriever.retrieve(query, top_n=top_n)
        
        if not context_docs:
            return "No relevant documents found.", []

        context_text = "\n".join(context_docs)
        prompt = f"Answer the following question based on the provided context.\n\nContext:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_length=150)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return answer, context_docs
