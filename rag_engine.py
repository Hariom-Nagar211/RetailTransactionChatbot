import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai

class RAGEngine:
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2'):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.transactions = []
        self.texts = []
        self.embeddings = None

    def load_and_process_data(self, filepath):
        """
        Task 1: Load & Preprocess Transactional Data
        """
        with open(filepath, 'r') as f:
            self.transactions = json.load(f)
        
        self.texts = []
        for t in self.transactions:
            # Convert each transaction into a descriptive text string
            text = f"On {t['date']}, {t['customer']} purchased a {t['product']} for {t['amount']}."
            self.texts.append(text)
        
        return self.texts

    def create_embeddings(self):
        """
        Task 2: Create Embeddings
        """
        if not self.texts:
            return None
        self.embeddings = self.embedding_model.encode(self.texts)
        return self.embeddings

    def retrieve_transactions(self, query, top_k=3):
        """
        Task 3: Implement Similarity-Based Retriever
        """
        if self.embeddings is None:
            return []
        
        query_embedding = self.embedding_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top_k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append(self.texts[idx])
            
        return results

    def generate_answer(self, query, context_texts, api_key, data_summary=""):
        """
        Task 4: Build the Chatbot Logic (Generation part)
        """
        context = "\n".join(context_texts)
        prompt = f"""You are a helpful assistant for a retail company. 
The dataset contains transactions from Jan 2024 to Mar 2024.
If the user asks about "this month", assume they are referring to the latest month in the data (March 2024) or ask for clarification.

Data Summary:
{data_summary}

Context from relevant transactions:
{context}

Question: {query}

Answer based ONLY on the provided context and data summary:"""

        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-2.0-flash')
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error with Google Gemini: {str(e)}"

    def get_dataframe(self):
        return pd.DataFrame(self.transactions)
