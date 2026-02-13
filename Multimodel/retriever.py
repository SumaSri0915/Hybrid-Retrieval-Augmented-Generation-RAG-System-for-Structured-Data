from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class Retriever:
    def __init__(self, retrieval_type="Sparse"):
        self.retrieval_type = retrieval_type
        self.documents = []
        self.tfidf_vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        self.dense_model = None
        self.document_embeddings = None

    def fit(self, documents):
        self.documents = documents
        if not documents:
            self.tfidf_matrix = None
            self.document_embeddings = None
            return

        # Always prepare Sparse
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)

        # Always prepare Dense to avoid query-time lag
        if self.dense_model is None:
            self.dense_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.document_embeddings = self.dense_model.encode(documents, convert_to_tensor=True)

    def retrieve(self, query, top_n=3):
        if not self.documents or top_n <= 0:
            return []

        if self.retrieval_type == "Sparse":
            return self._retrieve_sparse(query, top_n)
        elif self.retrieval_type == "Dense":
            return self._retrieve_dense(query, top_n)
        elif self.retrieval_type == "Hybrid" or self.retrieval_type == "Hybrid":
            return self._retrieve_hybrid(query, top_n)
        return []

    def _retrieve_sparse(self, query, top_n):
        if self.tfidf_matrix is None: return []
        query_vec = self.tfidf_vectorizer.transform([query])
        scores = (self.tfidf_matrix * query_vec.T).toarray().flatten()
        indices = np.argsort(scores)[::-1][:top_n]
        return [self.documents[i] for i in indices if scores[i] > 0]

    def _retrieve_dense(self, query, top_n):
        if self.document_embeddings is None:
            # Fallback if fit wasn't called properly
            if not self.documents: return []
            if self.dense_model is None:
                self.dense_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.document_embeddings = self.dense_model.encode(self.documents, convert_to_tensor=True)
            
        query_embedding = self.dense_model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, self.document_embeddings)[0]
        
        k = min(top_n, len(self.documents))
        if k <= 0: return []
        
        top_results = torch.topk(cos_scores, k=k)
        indices = top_results.indices.tolist()
        scores = top_results.values.tolist()
        return [self.documents[i] for i, s in zip(indices, scores) if s > 0.1]

    def _retrieve_hybrid(self, query, top_n):
        # Sparse scores
        if self.tfidf_matrix is None: return self._retrieve_dense(query, top_n)
        query_vec = self.tfidf_vectorizer.transform([query])
        sparse_scores = (self.tfidf_matrix * query_vec.T).toarray().flatten()
        
        # Normalize sparse scores
        if sparse_scores.max() > 0:
            sparse_scores = sparse_scores / sparse_scores.max()

        # Dense scores
        if self.document_embeddings is None:
            if self.dense_model is None:
                self.dense_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.document_embeddings = self.dense_model.encode(self.documents, convert_to_tensor=True)
        
        query_embedding = self.dense_model.encode(query, convert_to_tensor=True)
        dense_scores = util.cos_sim(query_embedding, self.document_embeddings)[0].cpu().numpy()

        # Hybrid score (simple average)
        hybrid_scores = (sparse_scores + dense_scores) / 2
        indices = np.argsort(hybrid_scores)[::-1][:top_n]
        return [self.documents[i] for i in indices if hybrid_scores[i] > 0.1]
