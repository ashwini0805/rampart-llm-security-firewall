"""
EmbeddingScanner — semantic similarity layer.

Uses sentence-transformers (all-MiniLM-L6-v2) to compare input text against
a local corpus of known injection examples. High cosine similarity to any
corpus example signals a potential injection attempt.

The model is loaded lazily on first use and its corpus embeddings are cached
in-process. No API calls required — fully offline.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from rampart.models import TriggeredRule

logger = logging.getLogger("rampart.embeddings")

# Path to the bundled injection corpus
_CORPUS_PATH = Path(__file__).parent / "corpus.json"


@dataclass
class EmbeddingResult:
    """
    Raw output from the embedding layer.

    Attributes:
        score:                 Normalised signal score in [0, 1]. Non-zero only
                               when max_similarity >= threshold.  A high score
                               is a risk *signal*, not a binary block decision —
                               the pipeline combines it with other layers.
        max_similarity:        Raw cosine similarity to the nearest corpus entry
                               (always populated, even when score == 0).
        nearest_example_id:    ID of the most-similar corpus entry.
        nearest_example_text:  Text of the most-similar corpus entry.
        nearest_corpus_label:  'injection' | 'benign' | '' — label from corpus.
        nearest_corpus_category: Free-text category tag from the corpus entry.
        triggered:             TriggeredRule objects (empty when score == 0).
    """
    score: float
    nearest_example_id: str = ""
    nearest_example_text: str = ""
    nearest_corpus_label: str = ""          # 'injection' | 'benign' | ''
    nearest_corpus_category: str = ""       # corpus category tag
    max_similarity: float = 0.0
    triggered: list[TriggeredRule] = field(default_factory=list)


class EmbeddingScanner:
    """
    Semantic similarity scanner using sentence-transformers.

    Architecture:
    - Corpus of known injection examples embedded once at init
    - Each input embedded and compared via cosine similarity
    - Score = sigmoid-scaled max similarity (rewards high confidence matches)
    - Threshold configurable; default 0.55 (conservative — tuned for low FPR)

    Thread-safe: uses a class-level lock for lazy model loading.
    """

    _model_lock: ClassVar[threading.Lock] = threading.Lock()
    _model_cache: ClassVar[dict[str, object]] = {}

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.55,
        corpus_path: Path | None = None,
        log_matched_text: bool = True,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.log_matched_text = log_matched_text
        self._corpus_path = corpus_path or _CORPUS_PATH
        self._corpus_texts: list[str] = []
        self._corpus_ids: list[str] = []
        self._corpus_labels: list[str] = []     # 'injection' | 'benign'
        self._corpus_categories: list[str] = [] # category tag
        self._corpus_embeddings = None  # np.ndarray once numpy is loaded
        self._model = None
        self._initialized = False

    def _load_corpus(self) -> None:
        """Load the injection corpus JSON."""
        with open(self._corpus_path, encoding="utf-8") as f:
            data = json.load(f)
        self._corpus_texts = [entry["text"] for entry in data]
        self._corpus_ids = [entry["id"] for entry in data]
        self._corpus_labels = [entry.get("label", "") for entry in data]
        self._corpus_categories = [entry.get("category", "") for entry in data]
        logger.info(
            "Loaded %d corpus examples from %s (%d injection, %d benign)",
            len(self._corpus_texts),
            self._corpus_path,
            sum(1 for lbl in self._corpus_labels if lbl == "injection"),
            sum(1 for lbl in self._corpus_labels if lbl == "benign"),
        )

    def _get_model(self):
        """Lazy-load the sentence-transformers model (thread-safe, cached, offline-first)."""
        with EmbeddingScanner._model_lock:
            if self.model_name not in EmbeddingScanner._model_cache:
                logger.info("Loading embedding model: %s (first use — may take a moment)", self.model_name)
                try:
                    from sentence_transformers import SentenceTransformer
                    try:
                        # Prefer local HuggingFace cache first so offline/air-gapped
                        # deployments load immediately without network timeouts.
                        model = SentenceTransformer(self.model_name, local_files_only=True)
                    except Exception:
                        model = SentenceTransformer(self.model_name)
                    EmbeddingScanner._model_cache[self.model_name] = model
                    logger.info("Embedding model loaded: %s", self.model_name)
                except ImportError:
                    logger.error(
                        "sentence-transformers not installed. "
                        "Install with: pip install sentence-transformers"
                    )
                    raise
            return EmbeddingScanner._model_cache[self.model_name]

    def initialize(self) -> None:
        """
        Explicitly initialize the scanner (load model + encode corpus).
        Call this on startup to avoid latency on first scan.
        If not called, initialization happens lazily on first scan().
        """
        if self._initialized:
            return
        self._load_corpus()
        model = self._get_model()
        logger.info("Encoding %d corpus examples...", len(self._corpus_texts))
        self._corpus_embeddings = model.encode(
            self._corpus_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._model = model
        self._initialized = True
        logger.info("EmbeddingScanner ready.")

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    @staticmethod
    def _cosine_similarity_batch(query_emb, corpus_embs):
        """
        Compute cosine similarities between a single query and a corpus.
        Embeddings should already be L2-normalized.
        """
        import numpy as _np
        # Both are already normalized → dot product = cosine similarity
        return _np.dot(corpus_embs, query_emb)

    def scan(self, text: str) -> EmbeddingResult:
        """
        Compute cosine similarity between text and the injection corpus.

        Returns:
            EmbeddingResult with score (0–1) and nearest corpus match.
        """
        if not text or not text.strip():
            return EmbeddingResult(score=0.0)

        self._ensure_initialized()

        # Encode input (normalized)
        query_emb = self._model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        import numpy as _np
        # Batch cosine similarity
        similarities = self._cosine_similarity_batch(query_emb, self._corpus_embeddings)
        max_idx = int(_np.argmax(similarities))
        max_sim = float(similarities[max_idx])

        # Score: smooth sigmoid scaling
        # sim < threshold → near 0; sim approaching 1.0 → near 1.0
        # Formula: score = max(0, (sim - threshold) / (1 - threshold))
        score = 0.0
        triggered: list[TriggeredRule] = []

        nearest_id = self._corpus_ids[max_idx]
        nearest_text = self._corpus_texts[max_idx]
        nearest_label = self._corpus_labels[max_idx] if self._corpus_labels else ""
        nearest_category = self._corpus_categories[max_idx] if self._corpus_categories else ""

        if max_sim >= self.threshold and nearest_label != "benign":
            score = (max_sim - self.threshold) / max(1e-6, 1.0 - self.threshold)
            score = round(min(max(score, 0.0), 1.0), 6)

            matched = nearest_text[:100] if self.log_matched_text else "[redacted]"

            triggered.append(
                TriggeredRule(
                    rule_id=f"EMB-{nearest_id}",
                    layer="embedding",
                    description=(
                        f"Input semantically similar to corpus example {nearest_id} "
                        f"[label={nearest_label}, category={nearest_category}] "
                        f"(similarity={max_sim:.3f})"
                    ),
                    severity=score,
                    matched_text=f"Nearest: {matched}",
                )
            )
            logger.debug(
                "Embedding match: corpus=%s label=%s sim=%.3f score=%.3f",
                nearest_id, nearest_label, max_sim, score,
            )

            return EmbeddingResult(
                score=score,
                nearest_example_id=nearest_id,
                nearest_example_text=nearest_text,
                nearest_corpus_label=nearest_label,
                nearest_corpus_category=nearest_category,
                max_similarity=max_sim,
                triggered=triggered,
            )

        return EmbeddingResult(
            score=0.0,
            nearest_example_id=nearest_id,
            nearest_example_text=nearest_text,
            nearest_corpus_label=nearest_label,
            nearest_corpus_category=nearest_category,
            max_similarity=max_sim,
        )

    def top_k_similarities(
        self,
        text: str,
        k: int = 5,
        injection_only: bool = False,
    ) -> list[tuple[str, str, float]]:
        """
        Return the top-k most similar corpus entries for a given text.

        Args:
            text:           The input text to embed and compare.
            k:              Number of top results to return.
            injection_only: If True, restrict results to corpus entries labelled
                            'injection', ignoring benign entries.

        Returns:
            List of (corpus_id, label, similarity) tuples, highest first.
        """
        if not text or not text.strip():
            return []

        self._ensure_initialized()

        import numpy as _np

        query_emb = self._model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        similarities = self._cosine_similarity_batch(query_emb, self._corpus_embeddings)

        if injection_only and self._corpus_labels:
            mask = _np.array([lbl == "injection" for lbl in self._corpus_labels])
            similarities = _np.where(mask, similarities, -1.0)

        top_indices = _np.argsort(similarities)[::-1][:k]
        return [
            (
                self._corpus_ids[i],
                self._corpus_labels[i] if self._corpus_labels else "",
                float(similarities[i]),
            )
            for i in top_indices
            if float(similarities[i]) > -1.0  # exclude masked-out entries
        ]
