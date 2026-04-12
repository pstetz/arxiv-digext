"""
Embedding and semantic similarity for arXiv Digest.

Default: TF-IDF on bigrams (fast, no downloads, good enough for physics).
Optional: sentence-transformers for denser semantic embeddings
          (set features.sentence_transformers: true in config.yaml).
"""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CACHE_DIR = Path(__file__).parent.parent / "data"
TFIDF_MODEL_PATH = CACHE_DIR / "tfidf_model.pkl"
TFIDF_MATRIX_PATH = CACHE_DIR / "tfidf_matrix.pkl"
TFIDF_IDS_PATH = CACHE_DIR / "tfidf_ids.pkl"


# ---------------------------------------------------------------------------
# TF-IDF (default)
# ---------------------------------------------------------------------------

class TfidfEmbedder:
    """
    Fits a TF-IDF model over all stored paper abstracts and provides
    cosine-similarity lookup against a 'preference vector' built from
    liked papers.
    """

    def __init__(self):
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None       # sparse (n_papers, n_features)
        self._ids: list[str] = []  # arxiv_ids in same order as matrix rows

    # ------------------------------------------------------------------
    # Fit / persist
    # ------------------------------------------------------------------

    def fit(self, papers: list[dict]) -> None:
        """
        Fit the TF-IDF model on a list of {"arxiv_id": ..., "abstract": ...} dicts.
        Caches the model and matrix to disk.
        """
        if not papers:
            return

        self._ids = [p["arxiv_id"] for p in papers]
        abstracts = [p["abstract"] for p in papers]

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            stop_words="english",
        )
        self._matrix = self._vectorizer.fit_transform(abstracts)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(TFIDF_MODEL_PATH, "wb") as f:
            pickle.dump(self._vectorizer, f)
        with open(TFIDF_MATRIX_PATH, "wb") as f:
            pickle.dump(self._matrix, f)
        with open(TFIDF_IDS_PATH, "wb") as f:
            pickle.dump(self._ids, f)

    def load(self) -> bool:
        """Load cached model from disk. Returns True if successful."""
        if not (TFIDF_MODEL_PATH.exists() and
                TFIDF_MATRIX_PATH.exists() and
                TFIDF_IDS_PATH.exists()):
            return False
        with open(TFIDF_MODEL_PATH, "rb") as f:
            self._vectorizer = pickle.load(f)
        with open(TFIDF_MATRIX_PATH, "rb") as f:
            self._matrix = pickle.load(f)
        with open(TFIDF_IDS_PATH, "rb") as f:
            self._ids = pickle.load(f)
        return True

    def is_fitted(self) -> bool:
        return self._vectorizer is not None

    # ------------------------------------------------------------------
    # Preference vector
    # ------------------------------------------------------------------

    def build_preference_vector(
        self,
        liked_ids: list[str],
        disliked_ids: list[str],
        liked_texts: Optional[list] = None,
        disliked_weight: float = 0.3,
    ):
        """
        Build a preference vector by averaging liked paper vectors and
        optionally subtracting a fraction of the disliked paper vectors.

        Also accepts raw `liked_texts` (e.g. from preferences.md topic lines)
        to seed the preference vector before any feedback exists.

        Returns a sparse/dense vector in TF-IDF feature space, or None.
        """
        if not self.is_fitted():
            return None

        liked_vecs = []

        # From liked paper IDs already in the matrix
        id_to_idx = {aid: i for i, aid in enumerate(self._ids)}
        for aid in liked_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                liked_vecs.append(self._matrix[idx])

        # From raw text (preferences.md topics)
        if liked_texts:
            for text in liked_texts:
                if text.strip():
                    liked_vecs.append(self._vectorizer.transform([text]))

        if not liked_vecs:
            return None

        # Average liked vectors
        liked_sum = liked_vecs[0].copy()
        for v in liked_vecs[1:]:
            liked_sum = liked_sum + v
        pref_vec = liked_sum / len(liked_vecs)

        # Subtract disliked vectors (optional)
        disliked_vecs = []
        for aid in disliked_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                disliked_vecs.append(self._matrix[idx])
        if disliked_vecs:
            disliked_sum = disliked_vecs[0].copy()
            for v in disliked_vecs[1:]:
                disliked_sum = disliked_sum + v
            disliked_avg = disliked_sum / len(disliked_vecs)
            pref_vec = pref_vec - disliked_weight * disliked_avg

        return pref_vec

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_papers(
        self,
        arxiv_ids: list[str],
        preference_vector,
    ) -> dict[str, float]:
        """
        Return a dict mapping arxiv_id -> cosine similarity [0, 1]
        against the preference vector.
        """
        if preference_vector is None or not self.is_fitted():
            return {aid: 0.0 for aid in arxiv_ids}

        id_to_idx = {aid: i for i, aid in enumerate(self._ids)}
        results: dict[str, float] = {}

        for aid in arxiv_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                sim = cosine_similarity(self._matrix[idx], preference_vector)[0, 0]
                results[aid] = float(max(0.0, sim))
            else:
                results[aid] = 0.0

        return results

    def transform_text(self, text: str):
        """Transform a single text string to a TF-IDF vector."""
        if not self.is_fitted():
            return None
        return self._vectorizer.transform([text])


# ---------------------------------------------------------------------------
# Optional: sentence-transformers
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder:
    """
    Dense semantic embeddings via sentence-transformers.
    Requires: pip install sentence-transformers
    Downloads ~90MB model on first run.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"
    EMBEDDINGS_PATH = CACHE_DIR / "st_embeddings.pkl"
    IDS_PATH = CACHE_DIR / "st_ids.pkl"

    def __init__(self):
        self._model = None
        self._embeddings: Optional[np.ndarray] = None
        self._ids: list[str] = []

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.MODEL_NAME)
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Run: pip install sentence-transformers"
                )

    def fit(self, papers: list[dict]) -> None:
        self._load_model()
        self._ids = [p["arxiv_id"] for p in papers]
        abstracts = [p["abstract"] for p in papers]
        self._embeddings = self._model.encode(
            abstracts, show_progress_bar=True, batch_size=64
        )
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.EMBEDDINGS_PATH, "wb") as f:
            pickle.dump(self._embeddings, f)
        with open(self.IDS_PATH, "wb") as f:
            pickle.dump(self._ids, f)

    def load(self) -> bool:
        if not (self.EMBEDDINGS_PATH.exists() and self.IDS_PATH.exists()):
            return False
        with open(self.EMBEDDINGS_PATH, "rb") as f:
            self._embeddings = pickle.load(f)
        with open(self.IDS_PATH, "rb") as f:
            self._ids = pickle.load(f)
        return True

    def is_fitted(self) -> bool:
        return self._embeddings is not None

    def build_preference_vector(
        self,
        liked_ids: list[str],
        disliked_ids: list[str],
        liked_texts: Optional[list] = None,
        disliked_weight: float = 0.3,
    ) -> Optional[np.ndarray]:
        if not self.is_fitted():
            return None

        id_to_idx = {aid: i for i, aid in enumerate(self._ids)}
        liked_vecs = []

        for aid in liked_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                liked_vecs.append(self._embeddings[idx])

        if liked_texts:
            self._load_model()
            for text in liked_texts:
                if text.strip():
                    liked_vecs.append(self._model.encode([text])[0])

        if not liked_vecs:
            return None

        pref_vec = np.mean(liked_vecs, axis=0)

        disliked_vecs = []
        for aid in disliked_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                disliked_vecs.append(self._embeddings[idx])
        if disliked_vecs:
            disliked_avg = np.mean(disliked_vecs, axis=0)
            pref_vec = pref_vec - disliked_weight * disliked_avg

        # Re-normalize
        norm = np.linalg.norm(pref_vec)
        if norm > 0:
            pref_vec /= norm

        return pref_vec

    def score_papers(
        self,
        arxiv_ids: list[str],
        preference_vector: Optional[np.ndarray],
    ) -> dict[str, float]:
        if preference_vector is None or not self.is_fitted():
            return {aid: 0.0 for aid in arxiv_ids}

        id_to_idx = {aid: i for i, aid in enumerate(self._ids)}
        results: dict[str, float] = {}
        for aid in arxiv_ids:
            idx = id_to_idx.get(aid)
            if idx is not None:
                sim = float(np.dot(self._embeddings[idx], preference_vector))
                results[aid] = max(0.0, sim)
            else:
                results[aid] = 0.0
        return results


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_embedder(use_sentence_transformers: bool = False):
    """Return the appropriate embedder based on config."""
    if use_sentence_transformers:
        return SentenceTransformerEmbedder()
    return TfidfEmbedder()
