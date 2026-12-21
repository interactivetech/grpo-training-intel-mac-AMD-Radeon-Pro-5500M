"""Capture exact selected-token probabilities without retaining vocabulary scores."""
import torch
from transformers import LogitsProcessor


class SelectedLogProbs(LogitsProcessor):
    def __init__(self, temperature):
        self.temperature = temperature
        self.previous = None
        self.selected = []

    def _record(self, input_ids):
        if self.previous is not None:
            self.selected.append(self.previous.gather(
                -1, input_ids[:, -1:]).squeeze(-1))

    def __call__(self, input_ids, scores):
        self._record(input_ids)
        scores = scores.float() / self.temperature
        self.previous = scores.log_softmax(-1)
        return scores

    def finish(self, output_ids):
        self._record(output_ids)
        self.previous = None
        return torch.stack(self.selected, dim=1).cpu().tolist()
