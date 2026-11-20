import numpy as np

from utils.helpers import split_sentences


def compute_metrics(summary: str, original_text: str, vectors: np.ndarray, embedder) -> dict:
    """
    Reference-free summary quality metrics (all embeddings are L2-normalised):

    - semantic_similarity: cosine(summary, mean of chunk embeddings)
    - coverage: mean over chunks of the best cosine to any summary sentence —
      how well each part of the document is represented
    - compression_ratio: words(summary) / words(original)
    """
    metrics = {}
    len_s = max(1, len(summary.split()))
    len_o = max(1, len(original_text.split()))
    metrics["compression_ratio"] = round(len_s / len_o, 4)

    if vectors is None or not len(vectors) or not summary.strip():
        return metrics
    try:
        sentences = [s for s in split_sentences(summary) if len(s.split()) >= 3] or [summary]
        emb = embedder.embed([summary] + sentences)
        sum_vec, sent_vecs = emb[0], emb[1:]

        centroid = vectors.mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        metrics["semantic_similarity"] = round(float(sum_vec @ centroid), 4)
        metrics["coverage"] = round(float((vectors @ sent_vecs.T).max(axis=1).mean()), 4)
    except Exception as e:
        metrics["error"] = str(e)
    return metrics
