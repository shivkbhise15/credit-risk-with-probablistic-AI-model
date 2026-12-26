"""Reproducible stratified train/test splitting."""

from sklearn.model_selection import train_test_split


def stratified_split(features, target, *, test_size: float = 0.2, random_seed: int = 42):
    """Split features and labels while preserving class proportions."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1.")
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_seed,
        stratify=target,
    )
