"""Shared splits loader for all downstream datasets.

Reads a splits JSON with plain train/val/test keys (BraTS-MEN, CARE) or the
nested fold format, and exposes the interface the yucca data modules expect.
"""

import json


class SplitsConfig:
    def __init__(self, path, verbose=True):
        with open(path) as f:
            s = json.load(f)

        if "train" in s and "val" in s:
            self._train = s["train"]
            self._val = s["val"]
            self._test = s.get("test", [])
        elif "splits" in s:
            self._train = s["splits"][0]["train"]
            self._val = s["splits"][0]["val"]
            self._test = s.get("test", [])
        else:
            raise ValueError(
                f"Unrecognised splits format in {path}; "
                f"expected 'train'/'val' keys or a 'splits' list. "
                f"Found: {sorted(s.keys())}"
            )

        if verbose:
            print(
                f"splits: train={len(self._train)} val={len(self._val)} "
                f"test={len(self._test)} (test untouched during training)"
            )

    def train(self, idx=0):
        return self._train

    def val(self, idx=0):
        return self._val

    def test(self):
        return self._test

    def get(self, split):
        """For eval scripts that need a split by name."""
        return {"train": self._train, "val": self._val, "test": self._test}[split]
