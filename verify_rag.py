import unittest
import os
from rag_engine import RAGEngine

class TestRAGEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAGEngine()
        cls.engine.load_and_process_data('transactions.json')
        cls.engine.create_embeddings()

    def test_data_loading(self):
        self.assertEqual(len(self.engine.transactions), 5)
        self.assertEqual(len(self.engine.texts), 5)
        self.assertIn("Amit purchased a Laptop", self.engine.texts[0])

    def test_retrieval(self):
        query = "What did Riya buy?"
        results = self.engine.retrieve_transactions(query, top_k=2)
        self.assertTrue(len(results) > 0)
        # Check if Riya's transactions are retrieved
        found_riya = any("Riya" in r for r in results)
        self.assertTrue(found_riya)

    def test_retrieval_amit(self):
        query = "Amit's spending"
        results = self.engine.retrieve_transactions(query, top_k=2)
        found_amit = any("Amit" in r for r in results)
        self.assertTrue(found_amit)

if __name__ == '__main__':
    unittest.main()
