from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .base import BaseDataset

# Bonn folder -> label (same labels as the Kaggle version of the dataset)
SET_TO_LABEL = {"S": 1, "F": 2, "N": 3, "O": 4, "Z": 5}
LABEL_TO_SET = {v: k for k, v in SET_TO_LABEL.items()}
NAMED_SUBSETS = {
    "all": ("S", "F", "N", "O", "Z"),
    "interictal_vs_ictal": ("S", "F", "N"),
    "focal_vs_ictal": ("S", "F"),
}
SEGMENT_LEN = 178
SAMPLING_RATE = 173.61  # Hz
SUPPORTED = {".mat", ".txt"}

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "eeg" / "raw"


class BonnEEGDataset(BaseDataset):
    """Bonn University EEG data, cut into 178-sample segments."""

    name = "eeg_bonn"

    def __init__(self, root=DEFAULT_ROOT, segment_len=SEGMENT_LEN, sets=None):
        self.root = Path(root)
        self.segment_len = segment_len
        self.sets = self._resolve_sets(sets)

    def _resolve_sets(self, sets):
        """Normalize subset selection to canonical Bonn set names."""
        if sets is None:
            return tuple(SET_TO_LABEL.keys())
        if isinstance(sets, str):
            key = sets.strip().lower()
            if key in NAMED_SUBSETS:
                return NAMED_SUBSETS[key]
            valid_named = ", ".join(sorted(NAMED_SUBSETS))
            valid_sets = ", ".join(SET_TO_LABEL)
            raise ValueError(
                f"Unknown Bonn EEG subset '{sets}'. "
                f"Use a named subset ({valid_named}) or a sequence of set names ({valid_sets})."
            )
        normalized = [str(s).strip().upper() for s in sets]
        if not normalized:
            raise ValueError(
                f"Bonn EEG 'sets' must be non-empty. Choose from: {', '.join(SET_TO_LABEL)}."
            )
        unknown = [s for s in normalized if s not in SET_TO_LABEL]
        if unknown:
            raise ValueError(
                f"Unknown Bonn EEG set(s) {unknown}. Valid sets: {', '.join(SET_TO_LABEL)}."
            )
        requested = set(normalized)
        # Keep canonical SET_TO_LABEL order so permutation/duplication yields identical splits.
        return tuple(k for k in SET_TO_LABEL if k in requested)

    def _read_signal(self, path):
        if path.suffix.lower() == ".txt":
            return np.loadtxt(path, dtype=float).ravel()
        mat = loadmat(path)
        arrays = [
            v for k, v in mat.items()
            if not k.startswith("__")
            and isinstance(v, np.ndarray)
            and v.dtype.kind in "fiu"
            and v.size > 1000
        ]
        if not arrays:
            raise ValueError(f"No signal array found in {path}")
        return arrays[0].astype(float).ravel()

    def load(self):
        X, y, groups = [], [], []
        L = self.segment_len
        for set_name in self.sets:
            label = SET_TO_LABEL[set_name]
            folder = self.root / set_name
            files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
            if not files:
                raise FileNotFoundError(f"No signal files found in {folder}")
            for f in files:
                signal = self._read_signal(f)
                for i in range(len(signal) // L):
                    X.append(signal[i * L:(i + 1) * L])
                    y.append(label)
                    groups.append(f"{set_name}_{f.stem}")
        return np.array(X), np.array(y), np.array(groups)
