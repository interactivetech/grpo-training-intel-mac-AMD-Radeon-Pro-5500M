"""Deterministic validation reservation, shared by train and evaluate."""
import random


def validation_indices(size, validation_size, seed):
    if not 0 <= validation_size < size:
        raise ValueError("Invalid validation size")
    return sorted(random.Random(seed).sample(range(size), validation_size))


def training_indices(size, validation_size, validation_seed, seed,
                     explicit=None, max_examples=None):
    held_out = set(validation_indices(size, validation_size, validation_seed))
    available = [i for i in range(size) if i not in held_out]
    if explicit is not None:
        subset = list(explicit)
        if not subset or len(set(subset)) != len(subset) or any(
            i < 0 or i >= size or i in held_out for i in subset
        ):
            raise ValueError("train_indices must be unique non-validation training rows.")
        return subset
    if max_examples is not None:
        if not 1 <= max_examples <= len(available):
            raise ValueError("max_train_examples exceeds available non-validation rows.")
        random.Random(seed).shuffle(available)
        return available[:max_examples]
    return available
