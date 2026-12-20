"""Rule-based GSM8K reward and GRPO group-relative advantages."""

from decimal import Decimal, InvalidOperation
import math
import re

# Numeric candidates in a final-answer tail. Supports integers, decimals,
# thousands separators, leading-decimal forms, and signed values.
_NUMBER_RE = re.compile(
    r"(?<![\d.])[+-]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)"
)


def normalize_number(text):
    """Return a normalized Decimal, stripping thousands commas and trailing dots."""
    if isinstance(text, Decimal):
        return text
    s = str(text).strip().replace(",", "")
    # GSM8K's extraction regex permits trailing dots; remove benign formatting.
    s = s.rstrip(".")
    # Remove a leading currency sign if the model wrote e.g. "$18".
    s = s.lstrip("$")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def extract_number_after_hash(text, strict=False):
    """Extract final numerical answer from the text after the last '####'.

    strict=True mirrors the common GSM8K regex (numeric token directly after
    ####). strict=False accepts any numeric token in the final answer tail,
    so outputs such as '#### Final Answer: \\boxed{18}' still reward the
    numerical answer. The last numeric token in the tail is used.
    """
    idx = text.rfind("####")
    if idx == -1:
        return None
    tail = text[idx + 4:]
    if strict:
        m = re.search(r"([+-]?[0-9.,]+)", tail.lstrip())
        if not m:
            return None
        raw = m.group(1).replace(",", "")
        raw = raw.rstrip(".")
        return raw
    matches = _NUMBER_RE.findall(tail)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def extract_final_answer(text, mode="final_numeric"):
    """Return normalized Decimal final answer, or None when none is found.

    Supported modes:
      final_numeric: robust rule-based extraction. Prefer the final numeric
                     token after the last #### marker; if that marker has no
                     numeric tail (e.g. '3####'), take the numeric token just
                     before the marker. Fall back to \\boxed{...} or a
                     'Final Answer' phrase when no numeric #### answer exists.
      numeric_after_hash: numeric token after the final #### marker only.
      strict_after_hash: numeric token immediately following #### only.
      boxed_fallback: numeric_after_hash plus \\boxed{...} fallback when there
                      is no numeric answer after ####.
    """
    if text is None:
        return None
    text = str(text)

    if mode == "strict_after_hash":
        raw = extract_number_after_hash(text, strict=True)
    elif mode == "numeric_after_hash":
        raw = extract_number_after_hash(text, strict=False)
    elif mode == "boxed_fallback":
        raw = extract_number_after_hash(text, strict=False)
        if raw is None:
            boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
            if boxed:
                nums = _NUMBER_RE.findall(boxed[-1])
                if nums:
                    raw = nums[-1]
    elif mode == "final_numeric":
        raw = extract_number_after_hash(text, strict=False)
        if raw is None:
            idx = text.rfind("####")
            if idx >= 0:
                # Some outputs put the number before the marker ('3####').
                nums_before = _NUMBER_RE.findall(text[:idx])
                if nums_before:
                    raw = nums_before[-1]
            if raw is None:
                boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
                if boxed:
                    nums = _NUMBER_RE.findall(boxed[-1])
                    if nums:
                        raw = nums[-1]
            if raw is None:
                markers = list(
                    re.finditer(r"(?:final\s+answer|answer\s+is)", text, flags=re.I)
                )
                if markers:
                    nums = _NUMBER_RE.findall(text[markers[-1].end():])
                    if nums:
                        raw = nums[-1]
    else:
        raise ValueError(f"Unknown reward extraction mode: {mode}")

    if raw is None:
        return None
    return normalize_number(raw)


def ground_truth_value(ground_truth):
    return normalize_number(ground_truth)


def reward_score(completion_text, ground_truth, mode="final_numeric"):
    """Rule-based GSM8K reward: 1.0 if final numeric answer equals ground truth."""
    pred = extract_final_answer(completion_text, mode=mode)
    gt = ground_truth_value(ground_truth)
    if pred is None or gt is None:
        return 0.0
    return 1.0 if pred == gt else 0.0


def compute_group_advantages(rewards, normalize=True, std_unbiased=True, eps=1e-4):
    """Group-relative advantage normalization for G completions per question."""
    group = [float(r) for r in rewards]
    g = len(group)
    if g == 0:
        return []
    mean = sum(group) / g
    centered = [r - mean for r in group]
    if not normalize:
        return centered

    if g == 1:
        std = 0.0
    elif std_unbiased:
        variance = sum((r - mean) ** 2 for r in group) / (g - 1)
        std = math.sqrt(variance)
    else:
        variance = sum((r - mean) ** 2 for r in group) / g
        std = math.sqrt(variance)

    denom = std + float(eps)
    return [c / denom for c in centered]
