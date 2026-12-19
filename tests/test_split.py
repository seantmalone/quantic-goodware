import numpy as np

from goodware.data.split import holdout_split


def synthetic(n_groups: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Groups of 1-4 rows; each group has one label (60% malware), a few groups are mixed."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 5, size=n_groups)
    group_labels = (rng.random(n_groups) < 0.6).astype(int)
    groups = np.repeat([f"g{i:04d}" for i in range(n_groups)], sizes)
    labels = np.repeat(group_labels, sizes)
    mixed = rng.choice(len(labels), size=10, replace=False)
    labels[mixed] = 1 - labels[mixed]
    return labels, groups


def test_partition_is_complete_and_disjoint():
    labels, groups = synthetic()
    dev, hold = holdout_split(labels, groups)
    assert len(np.intersect1d(dev, hold)) == 0
    assert np.array_equal(np.sort(np.concatenate([dev, hold])), np.arange(len(labels)))


def test_no_group_in_both_parts():
    labels, groups = synthetic()
    dev, hold = holdout_split(labels, groups)
    assert not set(groups[dev]) & set(groups[hold])


def test_size_and_stratification_roughly_preserved():
    labels, groups = synthetic()
    dev, hold = holdout_split(labels, groups)
    assert abs(len(hold) / len(labels) - 0.2) < 0.03
    assert abs(labels[hold].mean() - labels.mean()) < 0.03
    assert abs(labels[dev].mean() - labels.mean()) < 0.03


def test_deterministic_for_fixed_seed():
    labels, groups = synthetic()
    a = holdout_split(labels, groups, seed=42)
    b = holdout_split(labels, groups, seed=42)
    c = holdout_split(labels, groups, seed=7)
    assert np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])
