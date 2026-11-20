import numpy as np

from agents.base_agent import BaseAgent
from evaluation.scorer import compute_metrics


class AccuracyAgent(BaseAgent):
    def __init__(self, runtime):
        super().__init__("accuracy", runtime)

    def evaluate(self, summary: str, original_text: str, vectors: np.ndarray):
        return compute_metrics(summary, original_text, vectors, self.runtime.embedder)
