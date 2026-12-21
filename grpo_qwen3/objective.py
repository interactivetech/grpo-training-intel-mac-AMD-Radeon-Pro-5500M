"""Testable token objectives and accumulation normalization."""

def token_loss(logp, advantage, old_logp=None, epsilon=0.2):
    """Clipped GRPO surrogate; a detached baseline gives a fresh-policy gradient."""
    import torch
    old = logp.detach() if old_logp is None else old_logp.detach()
    ratio = torch.exp(logp - old)
    return -torch.minimum(ratio * advantage,
                          ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)


def sequence_denominator(loss_type, response_tokens, max_tokens):
    if loss_type == "grpo":
        return response_tokens
    if loss_type == "dr_grpo":
        return max_tokens
    if loss_type == "dapo":
        return 1  # global active-token denominator applied at optimizer boundary
    raise ValueError(f"Unknown loss_type: {loss_type}")


def gradient_multiplier(loss_type, configured_count, active_count, active_tokens,
                        loss_scale=1.0):
    """Correct normalization after skipped/truncated/final partial windows.

    Equal-reward but nontruncated samples remain in active_count/tokens; only
    masked samples are removed. The same multiplier unscales FP16 gradients.
    """
    denominator = active_tokens if loss_type == "dapo" else active_count
    if denominator <= 0:
        return None
    return configured_count / denominator / loss_scale
