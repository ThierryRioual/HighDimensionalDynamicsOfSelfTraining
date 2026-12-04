"""Check the join from cached CIFAR image IDs to official fine class marks."""

import numpy as np
import pytest

from experiments.cifar_dinov2 import CIFAR100Embeddings


def test_fine_class_metadata_joins_in_image_order_and_reuses_split(tmp_path, monkeypatch):
    embeddings = CIFAR100Embeddings(tmp_path, device="cpu", batch_size=2)
    reads = []

    def read_member(name):
        reads.append(name)
        if name == "meta":
            return {"coarse_label_names": ("first", "second"),
                    "fine_label_names": ("first_fine", "second_fine")}
        rows = 50_000 if name == "train" else 10_000
        return {
            "data": np.broadcast_to(np.uint8(0), (rows, 3072)),
            "coarse_labels": np.arange(rows) % 2,
            "fine_labels": np.arange(rows) % 10 + (0 if name == "train" else 10),
        }

    monkeypatch.setattr(embeddings, "read_cifar_member", read_member)
    images, coarse, ids = embeddings.read_cifar("train")
    selected = [3, 0, 6, 1]
    assert images.shape == (50_000, 32, 32, 3)
    np.testing.assert_array_equal(
        embeddings.fine_labels_for_ids("train", ids[selected], coarse_labels=coarse[selected]), selected,
    )
    assert reads.count("train") == 1
    np.testing.assert_array_equal(
        embeddings.fine_labels_for_ids("test", np.array([50_003, 50_001])), [13, 11],
    )
    assert embeddings.fine_names[0] == "first fine"

    with pytest.raises(ValueError, match="do not belong"):
        embeddings.fine_labels_for_ids("train", np.array([50_001]))
    with pytest.raises(ValueError, match="Coarse labels do not match"):
        embeddings.fine_labels_for_ids("train", np.array([3]), coarse_labels=np.array([0]))
