import os
import unittest

from chunk_docs import content_hash, split_text
from load_docs import fix_symbols
from rag import RAGPipeline
from app import ChatRequest


class PreprocessingTests(unittest.TestCase):
    def test_hash_keeps_financial_values_distinct(self):
        self.assertNotEqual(
            content_hash("The charge is 1.0% of the balance."),
            content_hash("The charge is 2.0% of the balance."),
        )

    def test_long_chunks_are_bounded_and_overlap(self):
        text = "word " * 900
        chunks = split_text(text, max_chars=200, overlap=30)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 200 for chunk in chunks))
        self.assertTrue(chunks[0][-20:] in chunks[1])

    def test_currency_and_bullet_glyphs_are_cleaned(self):
        self.assertEqual(fix_symbols("I1,000 \ufffd Fee"), "₹1,000 • Fee")

    def test_chat_request_rejects_whitespace_only_questions(self):
        with self.assertRaises(ValueError):
            ChatRequest(question="   ")


class RetrievalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["LLM_API_KEY"] = ""
        cls.pipeline = RAGPipeline()

    def test_retrieval_finds_source_for_policy_question(self):
        results, confident = self.pipeline.retrieve(
            "What extra interest rate do senior citizens get on fixed deposits?"
        )
        self.assertTrue(confident)
        self.assertIn("sample_1.pdf", [result["source"] for result in results])

    def test_follow_up_uses_the_previous_question_context(self):
        result = self.pipeline.answer(
            "Does that extra rate apply across all tenures?",
            history=[
                {
                    "role": "user",
                    "content": "What extra rate do senior citizens get on fixed deposits?",
                },
                {
                    "role": "assistant",
                    "content": (
                        "Under Section 1, senior citizens receive an extra "
                        "0.50% p.a. rate."
                    ),
                },
            ],
        )
        self.assertFalse(result["abstained"])
        self.assertIn("0.50%", result["answer"])
        self.assertIn("across all deposit tenures", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "sample_1.pdf")

    def test_answer_has_citations_and_unknown_question_abstains(self):
        result = self.pipeline.answer(
            "What additional rate do senior citizens receive on fixed deposits?"
        )
        self.assertFalse(result["abstained"])
        self.assertIn("0.50%", result["answer"])
        self.assertTrue(result["sources"])
        unknown = self.pipeline.answer(
            "What is the interest rate for FinBase home mortgages?"
        )
        self.assertTrue(unknown["abstained"])
        self.assertEqual(unknown["sources"], [])

    def test_answer_preserves_key_credit_card_amounts(self):
        result = self.pipeline.answer(
            "How is the credit card minimum amount due calculated?"
        )
        self.assertFalse(result["abstained"])
        self.assertTrue(result["answer"].startswith("Under Section"))
        self.assertIn("5%", result["answer"])
        self.assertIn("₹250", result["answer"])
        self.assertEqual(result["sources"][0]["source"], "sample_3.pdf")


if __name__ == "__main__":
    unittest.main()
