"""Capture exact selected-token probabilities without retaining vocabulary scores."""
import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList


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


def matched_generation_kwargs(temperature, stop_ids, pad_id, bos_id):
    """Build a full-support sampler and its behavior-log-prob recorder.

    Transformers 4.57.1 can replace fields equal to global defaults with
    model-specific defaults, even when a fresh GenerationConfig is supplied.
    Those later warpers would change the distribution *after* our recorder.
    Disable that merging and explicitly keep HF's sampling warpers neutral.
    """
    recorder = SelectedLogProbs(temperature)
    config = GenerationConfig(
        eos_token_id=sorted(stop_ids), bos_token_id=bos_id,
        pad_token_id=pad_id, do_sample=True, temperature=1.0,
        top_k=0, top_p=1.0, use_cache=True,
    )
    return {
        "generation_config": config,
        "use_model_defaults": False,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "logits_processor": LogitsProcessorList([recorder]),
    }, recorder
