import hashlib
import json
import logging
import os
import re
from pathlib import Path

import chromadb
import httpx
import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)
FOCUSED_QUERY_RRF_WEIGHT = 3.0
GENERIC_QUERY_TERMS = {
    "a", "an", "and", "are", "as", "at", "after", "before", "be", "by",
    "apply", "that",
    "can", "calculate", "calculated", "customer", "do", "does", "during",
    "for", "from", "get", "how", "i", "in", "interest", "is", "it", "its",
    "me", "my", "need", "of", "on", "or", "rate", "rates", "receive",
    "the", "to", "what", "when", "where", "which", "who", "why", "with",
    "would", "you", "your", "finbase", "offer", "long", "credit",
}
TERM_ALIASES = {
    "cardholder": "card",
    "cardholders": "card",
    "citizens": "citizen",
    "completed": "complete",
    "completes": "complete",
    "completing": "complete",
    "debits": "debit",
    "deposits": "deposit",
    "depositor": "deposit",
    "depositors": "deposit",
    "foreclose": "foreclosure",
    "foreclosed": "foreclosure",
    "foreclosing": "foreclosure",
    "fully": "full",
    "hours": "hour",
    "months": "month",
    "refunded": "refund",
    "refunds": "refund",
    "resets": "reset",
}


class LLMProviderError(RuntimeError):
    pass


class RAGPipeline:
    def __init__(self):
        self.chunks_path = Path(os.getenv("CHUNKS_PATH", BASE_DIR / "chunks.json"))
        self.db_path = Path(os.getenv("CHROMA_PATH", BASE_DIR / "chroma_db"))
        self.embedding_model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.llm_api_key = os.getenv("LLM_API_KEY", "").strip()
        self.llm_base_url = os.getenv(
            "LLM_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.chunks = self._load_chunks()
        if not self.chunks:
            raise RuntimeError(f"No document chunks found in {self.chunks_path}")

        self.embedder = TextEmbedding(model_name=self.embedding_model_name, threads=1)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            token_pattern=r"(?u)\b\w+\b",
            max_features=50000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(
            [chunk["text"] for chunk in self.chunks]
        )
        self.chunk_indices = {
            chunk["id"]: index for index, chunk in enumerate(self.chunks)
        }
        self.collection = self._load_vector_collection()

    def _load_chunks(self):
        if not self.chunks_path.is_file():
            raise RuntimeError(
                f"Chunk file not found: {self.chunks_path}. Run `python chunk_docs.py` first."
            )
        with self.chunks_path.open(encoding="utf-8") as chunk_file:
            chunks = json.load(chunk_file)
        return [
            chunk for chunk in chunks
            if isinstance(chunk.get("text"), str) and chunk["text"].strip()
        ]

    def _load_vector_collection(self):
        corpus_hash = hashlib.sha256(
            json.dumps(
                {
                    "embedding_model": self.embedding_model_name,
                    "embedding_backend": "fastembed-onnx",
                    "chunks": [
                        (chunk["id"], chunk["text"], chunk["source"], chunk["page"])
                        for chunk in self.chunks
                    ],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        client = chromadb.PersistentClient(path=str(self.db_path))
        collection_name = "finbase_support"
        collections = {collection.name: collection for collection in client.list_collections()}
        collection = collections.get(collection_name)
        if collection and collection.metadata.get("corpus_hash") != corpus_hash:
            client.delete_collection(collection_name)
            collection = None

        if collection is None:
            collection = client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine", "corpus_hash": corpus_hash},
            )
            document_embeddings = list(
                self.embedder.embed(
                    [chunk["text"] for chunk in self.chunks],
                    batch_size=32,
                )
            )
            embeddings = self._normalize_embeddings(document_embeddings)
            collection.add(
                ids=[chunk["id"] for chunk in self.chunks],
                embeddings=embeddings.tolist(),
                documents=[chunk["text"] for chunk in self.chunks],
                metadatas=[
                    {
                        "source": chunk["source"],
                        "category": chunk["category"],
                        "page": int(chunk["page"]),
                        "section": chunk["section"],
                    }
                    for chunk in self.chunks
                ],
            )
            logger.info("Indexed %s document chunks in ChromaDB", len(self.chunks))

        return collection

    @staticmethod
    def _normalize_embeddings(embeddings):
        vectors = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    @staticmethod
    def _search_query(question, history):
        words = question.split()
        follow_up = re.search(
            r"\b(it|they|them|that|those|these|this|also|what about|and)\b",
            question.lower(),
        )
        prior_questions = [
            message["content"]
            for message in reversed(history)
            if message["role"] == "user"
        ]
        if prior_questions and (len(words) < 8 or follow_up):
            return f"{prior_questions[0]} {question}"
        return question

    @staticmethod
    def _content_terms(text):
        terms = set()
        for term in re.findall(r"[\w.%₹]+", text.lower()):
            if len(term) < 2 or term in GENERIC_QUERY_TERMS:
                continue
            term = TERM_ALIASES.get(term, term)
            if term.endswith("s") and len(term) > 4:
                term = term[:-1]
            terms.add(term)
        return terms

    def retrieve(self, question, history=None, top_k=5):
        history = history or []
        search_query = self._search_query(question, history)
        query_embedding = self._normalize_embeddings(
            next(self.embedder.query_embed(search_query))
        )
        dense_results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(15, len(self.chunks)),
            include=["metadatas", "documents", "distances"],
        )

        sparse_query = self.vectorizer.transform([search_query])
        lexical_scores = (self.tfidf_matrix @ sparse_query.T).toarray().ravel()
        candidates = {}
        for rank, (chunk_id, distance) in enumerate(
            zip(dense_results["ids"][0], dense_results["distances"][0]), start=1
        ):
            index = self.chunk_indices[chunk_id]
            candidates[index] = {
                "dense_similarity": max(0.0, 1.0 - float(distance)),
                "lexical_score": float(lexical_scores[index]),
                "rrf": 1.0 / (60 + rank),
            }

        lexical_order = np.argsort(lexical_scores)[::-1][:15]
        for rank, index in enumerate(lexical_order, start=1):
            index = int(index)
            if index in candidates:
                candidates[index]["rrf"] += 1.0 / (60 + rank)
            else:
                candidates[index] = {
                    "dense_similarity": 0.0,
                    "lexical_score": float(lexical_scores[index]),
                    "rrf": 1.0 / (60 + rank),
                }

        if search_query != question:
            focused_embedding = self._normalize_embeddings(
                next(self.embedder.query_embed(question))
            )
            focused_dense_results = self.collection.query(
                query_embeddings=[focused_embedding.tolist()],
                n_results=min(15, len(self.chunks)),
                include=["metadatas", "documents", "distances"],
            )
            focused_lexical_scores = (
                self.tfidf_matrix @ self.vectorizer.transform([question]).T
            ).toarray().ravel()

            for rank, (chunk_id, distance) in enumerate(
                zip(
                    focused_dense_results["ids"][0],
                    focused_dense_results["distances"][0],
                ),
                start=1,
            ):
                index = self.chunk_indices[chunk_id]
                candidate = candidates.setdefault(
                    index,
                    {
                        "dense_similarity": 0.0,
                        "lexical_score": 0.0,
                        "rrf": 0.0,
                    },
                )
                candidate["dense_similarity"] = max(
                    candidate["dense_similarity"],
                    max(0.0, 1.0 - float(distance)),
                )
                candidate["lexical_score"] = max(
                    candidate["lexical_score"],
                    float(focused_lexical_scores[index]),
                )
                candidate["rrf"] += FOCUSED_QUERY_RRF_WEIGHT / (60 + rank)

            focused_lexical_order = np.argsort(focused_lexical_scores)[::-1][:15]
            for rank, index in enumerate(focused_lexical_order, start=1):
                index = int(index)
                candidate = candidates.setdefault(
                    index,
                    {
                        "dense_similarity": 0.0,
                        "lexical_score": 0.0,
                        "rrf": 0.0,
                    },
                )
                candidate["lexical_score"] = max(
                    candidate["lexical_score"],
                    float(focused_lexical_scores[index]),
                )
                candidate["rrf"] += FOCUSED_QUERY_RRF_WEIGHT / (60 + rank)

        ranked = sorted(candidates.items(), key=lambda item: item[1]["rrf"], reverse=True)
        query_terms = self._content_terms(search_query)
        confident = any(
            query_terms
            and len(query_terms & self._content_terms(self.chunks[index]["text"]))
            / len(query_terms) >= 0.6
            and (
                candidate["dense_similarity"] >= 0.22
                or candidate["lexical_score"] >= 0.08
            )
            for index, candidate in ranked[:10]
        )
        results = []
        for index, scores in ranked[:top_k]:
            chunk = self.chunks[index]
            results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "source": chunk["source"],
                "category": chunk["category"],
                "page": chunk["page"],
                "section": chunk["section"],
                "dense_similarity": round(scores["dense_similarity"], 4),
                "lexical_score": round(scores["lexical_score"], 4),
                "score": round(scores["rrf"], 5),
            })
        return results, confident

    @staticmethod
    def _extractive_answer(question, results):
        query_terms = RAGPipeline._content_terms(question)
        windows = []
        for citation, result in enumerate(results[:3], start=1):
            sentences = [
                sentence.strip(" •\t\r")
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", result["text"])
                if len(sentence.strip(" •\t\r")) >= 25
            ]
            for index in range(len(sentences)):
                for width in range(1, min(3, len(sentences) - index) + 1):
                    window = " ".join(sentences[index:index + width])
                    window_terms = RAGPipeline._content_terms(window)
                    overlap = len(query_terms & window_terms)
                    if overlap:
                        fact_signals = len(re.findall(
                            r"₹\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?%|"
                            r"\b\d+\s+(?:business\s+)?(?:days?|months?|years?|hours?)\b|"
                            r"\bT\+\d+\b",
                            window,
                            flags=re.IGNORECASE,
                        ))
                        windows.append((
                            overlap / max(1, len(query_terms)),
                            overlap,
                            fact_signals,
                            width,
                            -citation,
                            -index,
                            citation,
                            window,
                        ))

        selected = []
        if windows:
            best = max(windows)
            window = best[7]
            section_start = window.find("Under Section")
            if section_start > 0:
                window = window[section_start:]
            selected = [(best[6], window)]
        if not selected and results:
            selected = [(1, results[0]["text"][:700].strip())]

        return " ".join(f"{window} [{citation}]" for citation, window in selected)

    def _generate_answer(self, question, results, history):
        context = "\n\n".join(
            f"[{index}] Source: {result['source']}, page {result['page']}, "
            f"{result['section']}\n{result['text']}"
            for index, result in enumerate(results, start=1)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are FinBase's customer-support assistant. Answer only from the "
                    "provided source excerpts. Never infer missing policy details or "
                    "provide personal financial advice. Cite every factual policy claim "
                    "with the excerpt number, such as [1]. If the excerpts do not answer "
                    "the question, say that the available documents do not provide the "
                    "information. Keep the answer concise."
                ),
            }
        ]
        messages.extend(
            {"role": message["role"], "content": message["content"]}
            for message in history[-6:]
            if message["role"] in {"user", "assistant"}
        )
        messages.append({
            "role": "user",
            "content": f"Source excerpts:\n{context}\n\nCurrent question: {question}",
        })

        try:
            response = httpx.post(
                f"{self.llm_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.llm_api_key}"},
                json={
                    "model": self.llm_model,
                    "messages": messages,
                    "temperature": 0,
                },
                timeout=45,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Configured LLM provider returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(
                "Could not connect to the configured LLM provider."
            ) from exc

        try:
            answer = response.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMProviderError(
                "Configured LLM provider returned an unexpected response."
            ) from exc
        if not answer:
            raise LLMProviderError("Configured LLM provider returned an empty answer.")

        valid_citations = {str(index) for index in range(1, len(results) + 1)}
        citations = set(re.findall(r"\[(\d+)\]", answer))
        if citations - valid_citations:
            raise LLMProviderError("LLM answer contained an invalid source citation.")
        if not citations:
            answer += f" [{1}]"
        return answer

    def answer(self, question, history=None):
        history = history or []
        results, confident = self.retrieve(question, history=history)
        if not confident:
            return {
                "answer": (
                    "I couldn't find this information in the available FinBase documents. "
                    "Please check with FinBase support for confirmation."
                ),
                "sources": [],
                "mode": "abstain",
                "abstained": True,
            }

        source_results = results[:3]
        if self.llm_api_key:
            answer = self._generate_answer(question, source_results, history)
            mode = "llm"
        else:
            answer = self._extractive_answer(question, source_results)
            mode = "extractive"

        sources = [
            {
                "citation": index,
                "source": result["source"],
                "page": result["page"],
                "section": result["section"],
                "excerpt": result["text"][:1800],
                "dense_similarity": result["dense_similarity"],
                "lexical_score": result["lexical_score"],
            }
            for index, result in enumerate(source_results, start=1)
        ]
        return {
            "answer": answer,
            "sources": sources,
            "mode": mode,
            "abstained": False,
        }
