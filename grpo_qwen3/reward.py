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
        return text if text.is_finite() else None
    s = str(text).strip().replace(",", "")
    # GSM8K's extraction regex permits trailing dots; remove benign formatting.
    s = s.rstrip(".")
    # Remove a leading currency sign if the model wrote e.g. "$18".
    s = s.lstrip("$")
    try:
        value = Decimal(s)
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def _legacy_extract_number_after_hash(text, strict=False):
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


def _legacy_extract_final_answer(text, mode="final_numeric"):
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
        raw = _legacy_extract_number_after_hash(text, strict=True)
    elif mode == "numeric_after_hash":
        raw = _legacy_extract_number_after_hash(text, strict=False)
    elif mode == "boxed_fallback":
        raw = _legacy_extract_number_after_hash(text, strict=False)
        if raw is None:
            boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
            if boxed:
                nums = _NUMBER_RE.findall(boxed[-1])
                if nums:
                    raw = nums[-1]
    elif mode == "final_numeric":
        raw = _legacy_extract_number_after_hash(text, strict=False)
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


# Explicit terminal-answer parser. Never use ground truth to choose among
# candidates. Trailing time/context quantities are recognized narrowly; other
# multiple-number claims are ambiguous and deliberately receive no answer.
_NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+"
_CANONICAL = re.compile(r"\s*####[ \t]+(" + _NUM + r")\s*\.?\s*\Z")
_STRICT = re.compile(r"\s*(" + _NUM + r")(?![\d,\w]|\.\d|\s*/\s*\d)")
_MARKER = re.compile(r"####|(?:\bfinal\s+answer\b|\banswer\s+is\b)\s*:?", re.I)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_QUALIFIER = re.compile(
    r"\b(?:after|over|in|by|for|during|per|at|within|across\s+the|of\s+all|after\s+ordering|by\s+buying|to\s+fill|will\s+last\s+the)\s+"
    r"(?:approximately\s+)?[\$*\s]*$", re.I
)
_QUALIFIER_UNIT = re.compile(
    r"\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"am\b|pm\b|people\b|(?:of\s+)?the\s+|stalls?\b|playlists?\b|"
    r"balloons?\b|flowers?\b|friends?\b|tests?\b|boxes?\b|bags?\b|a\s+(?:pound|day|hour)\b|"
    r"\$)", re.I
)

def _claim_numbers(claim):
    """Return distinct non-contextual numbers, or None for ambiguous syntax."""
    claim = claim.strip(" \n\t:*$#")
    if not claim:
        return set()
    # Prefer an explicit scalar box (even if surrounding explanatory prose has
    # fractions). Multiple conflicting explicit boxes remain ambiguous.
    boxes = _BOXED.findall(claim)
    if boxes:
        clean = [b.replace(r"\%", "%").strip().rstrip("%").strip() for b in boxes]
        if all(re.fullmatch(_NUM, b) for b in clean):
            vals = {normalize_number(b) for b in clean}
            return vals if len(vals) == 1 else None
    # A terminal equality can give an explicit result; never evaluate its LHS.
    if "=" in claim:
        claim = claim.rsplit("=", 1)[1]
    # GSM8K stores percentages as scalar numbers (e.g. 20% -> 20).
    if re.search(r"\d\s*(?:/|[–—]|\s+-\s+)\s*\d*", claim):
        return None
    # Keep boxed values while ignoring presentational markup.
    claim = claim.replace("\\$", "$").replace("**", "").replace("$", "").replace("\\text", "")
    values = set()
    for m in _NUMBER_RE.finditer(claim):
        before, after = claim[:m.start()], claim[m.end():]
        if _QUALIFIER.search(before) and _QUALIFIER_UNIT.match(after.lstrip("}")):
            continue
        v = normalize_number(m.group())
        if v is not None:
            values.add(v)
    return values


def canonical_format(text):
    """Exactly one marker and a terminal standalone numeric answer."""
    if not text or text.count("####") != 1:
        return False
    # Require the marker to occur on its own answer line.
    return bool(_CANONICAL.fullmatch(text[text.rfind("####"):]) and
                (text.rfind("####") == 0 or
                 not text[:text.rfind("####")].rsplit("\n", 1)[-1].strip()))


def _new_final_answer(text, allow_boxed=True, allow_phrase=True):
    if not text:
        return None
    pattern = _MARKER if allow_phrase else re.compile(r"####")
    markers = list(pattern.finditer(text))
    if markers:
        claims = []
        for i, marker in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            claim = text[marker.end():end]
            if i + 1 < len(markers) and (re.match(r"\s*step\b", claim, re.I) or
                                          claim.strip().endswith("?")):
                continue
            vals = _claim_numbers(claim)
            claims.append(vals)
        # Earlier markers may be headings/steps. A final explicit answer takes
        # precedence over preceding intermediate reasoning; repeated final
        # claims with distinct scalar answers are ambiguous.
        nonempty = [c for c in claims if c is None or c]
        if nonempty:
            last = nonempty[-1]
            if last is None or len(last) != 1:
                return None
            # When multiple explicit single-number claims disagree, abstain.
            singles = set().union(*(c for c in nonempty if c is not None and len(c) == 1))
            if len(singles) > 1:
                return None
            return next(iter(last))
        # Only recover a number immediately before an empty terminal hash.
        if text.rstrip().endswith("####"):
            m = re.search(r"(" + _NUM + r")\s*$", text.rstrip()[:-4])
            if m:
                return normalize_number(m.group())
    if allow_boxed:
        boxes = _BOXED.findall(text)
        if boxes:
            vals = [_claim_numbers(box) for box in boxes]
            if all(v is not None and len(v) == 1 for v in vals):
                unique = set().union(*vals)
                return next(iter(unique)) if len(unique) == 1 else None
    return None


def extract_number_after_hash(text, strict=False):
    """Extract the numeric value after a hash; strict mode anchors at marker."""
    if text is None or "####" not in text:
        return None
    if strict:
        m = _STRICT.match(text.rsplit("####", 1)[1])
        return m.group(1) if m else None
    value = _new_final_answer(text, allow_boxed=False, allow_phrase=False)
    return str(value) if value is not None else None


def extract_final_answer(text, mode="final_numeric"):
    """Conservative parser; legacy modes preserve historical reported metrics."""
    if text is None:
        return None
    text = str(text)
    if mode.startswith("legacy_"):
        return _legacy_extract_final_answer(text, mode=mode[len("legacy_"):])
    if mode == "strict_after_hash":
        raw = extract_number_after_hash(text, strict=True)
        return normalize_number(raw) if raw is not None else None
    if mode == "canonical":
        return normalize_number(_CANONICAL.fullmatch(text[text.rfind("####"):]).group(1)) if canonical_format(text) else None
    if mode == "final_numeric":
        return _new_final_answer(text)
    if mode == "numeric_after_hash":
        return _new_final_answer(text, allow_boxed=False, allow_phrase=False)
    if mode == "boxed_fallback":
        return _new_final_answer(text, allow_boxed=True, allow_phrase=False)
    raise ValueError(f"Unknown reward extraction mode: {mode}")


def score_completion(text, ground_truth, mode="final_numeric", *, found_eos=None,
                     truncated=False, format_bonus=0.0, require_eos=False):
    """Keep accuracy, formatting, termination and shaped RL reward separate."""
    pred = extract_final_answer(text, mode)
    truth = normalize_number(ground_truth)
    correct = pred is not None and truth is not None and pred == truth
    valid_format = canonical_format(text)
    reward = float(correct) * (1.0 + format_bonus * valid_format)
    if require_eos and (not found_eos or truncated):
        reward = 0.0
    return {"extracted_answer": str(pred) if pred is not None else None,
            "correct": bool(correct), "canonical_format": valid_format,
            "marker_count": text.count("####"), "found_eos": found_eos,
            "truncated": bool(truncated), "reward": reward}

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
