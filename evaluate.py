import json
import re
import sys
from pathlib import Path

from rag import RAGPipeline

BASE_DIR = Path(__file__).resolve().parent
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "were", "with",
}


def words(text):
    return {
        term.lower() for term in re.findall(r"[\w.%₹]+", text)
        if len(term) > 1 and term.lower() not in STOP_WORDS
    }


def evaluate():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with (BASE_DIR / "evaluation_set.json").open(encoding="utf-8") as data_file:
        cases = json.load(data_file)
    pipeline = RAGPipeline()

    retrieval_hits = []
    reciprocal_ranks = []
    fact_coverages = []
    groundedness_scores = []
    citation_accuracies = []
    abstention_correct = []

    for case in cases:
        ranked_chunks, _ = pipeline.retrieve(case["question"], top_k=5)
        actual_sources = [chunk["source"] for chunk in ranked_chunks]
        expected_source = case["expected_source"]
        if expected_source:
            retrieval_hits.append(expected_source in actual_sources)
            rank = next(
                (index for index, source in enumerate(actual_sources, start=1)
                 if source == expected_source),
                None,
            )
            reciprocal_ranks.append(1 / rank if rank else 0)
        answer = pipeline.answer(case["question"])
        abstention_correct.append(
            answer["abstained"] == (expected_source is None)
        )
        if expected_source:
            answer_text = answer["answer"]
            expected_terms = case["expected_answer_terms"]
            fact_coverages.append(
                sum(term.lower() in answer_text.lower() for term in expected_terms)
                / max(1, len(expected_terms))
            )
            evidence = " ".join(source["excerpt"] for source in answer["sources"])
            answer_words = words(answer_text)
            groundedness_scores.append(
                len(answer_words & words(evidence)) / max(1, len(answer_words))
            )
            citation_accuracies.append(
                any(source["source"] == expected_source for source in answer["sources"])
            )
        print(
            f"{case['question']}\n"
            f"  Retrieved: {', '.join(actual_sources[:3]) or 'none'}\n"
            f"  Answer: {answer['answer'][:240]}\n"
        )

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    metrics = {
        "questions": len(cases),
        "retrieval_hit_at_5": mean(retrieval_hits),
        "mean_reciprocal_rank": mean(reciprocal_ranks),
        "answer_fact_term_coverage": mean(fact_coverages),
        "answer_evidence_token_overlap": mean(groundedness_scores),
        "source_citation_accuracy_at_3": mean(citation_accuracies),
        "abstention_accuracy": mean(abstention_correct),
    }
    print("Metrics (fractions from 0 to 1):")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate()
