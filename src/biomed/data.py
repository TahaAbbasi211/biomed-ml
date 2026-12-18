"""Data containers for multi-channel biomedical signals and auxiliary features."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class SampleMetadata:
    """Aligned columns for subject splits and independent recording contexts."""

    subject_ids: np.ndarray
    record_ids: np.ndarray
    sample_ids: np.ndarray
    sample_positions: np.ndarray

    def __post_init__(self):
        for name in ("subject_ids", "record_ids", "sample_ids", "sample_positions"):
            col = np.array(getattr(self, name), copy=True)
            if col.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional array")
            if name == "sample_positions":
                if col.dtype.kind not in "iu" or np.any(col < 0):
                    raise ValueError("sample_positions must be nonnegative integers")
            elif col.dtype.kind != "U" or np.any(col == ""):
                raise ValueError(f"{name} must contain nonempty strings")
            col.setflags(write=False)
            object.__setattr__(self, name, col)
        if any(len(col) != len(self) for col in
               (self.record_ids, self.sample_ids, self.sample_positions)):
            raise ValueError("Sample metadata length mismatch")
        if len(np.unique(self.sample_ids)) != len(self):
            raise ValueError("Duplicate sample IDs in metadata")

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            index = [index]
        return SampleMetadata(self.subject_ids[index], self.record_ids[index],
                              self.sample_ids[index], self.sample_positions[index])

    def validate_alignment(self, X, y, record_ids):
        if len(X) != len(self) or len(y) != len(self):
            raise ValueError("Data and sample metadata length mismatch")
        if not np.array_equal(self.record_ids, record_ids):
            if np.shape(record_ids) == self.record_ids.shape:
                mismatch = self.record_ids != np.asarray(record_ids)
                raise ValueError(f"Record groups mismatch at records "
                                 f"{np.unique(self.record_ids[mismatch])}, subjects "
                                 f"{np.unique(self.subject_ids[mismatch])}")
            raise ValueError("Record groups do not match sample metadata")


class SignalBatch:
    """Container pairing multi-channel signals (N, C, T) with optional aux (N, K)."""

    def __init__(self, signals, aux=None, signal_names=None, aux_names=None):
        arr = np.asarray(signals)
        if arr.ndim == 2:
            arr = arr[:, None, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"signals must be 2D (N, T) or 3D (N, C, T), got {arr.ndim}D."
            )
        dtype = np.float32 if arr.dtype == np.float32 else float
        self.signals = arr.astype(dtype, copy=False)

        if aux is None:
            self.aux = None
        else:
            aux_arr = np.asarray(aux)
            if aux_arr.ndim == 1:
                aux_arr = aux_arr[:, None]
            elif aux_arr.ndim != 2:
                raise ValueError(
                    f"aux must be 1D (N,) or 2D (N, K), got {aux_arr.ndim}D."
                )
            if len(aux_arr) != len(self.signals):
                raise ValueError(
                    f"aux length ({len(aux_arr)}) does not match signals ({len(self.signals)})."
                )
            aux_dtype = np.float32 if aux_arr.dtype == np.float32 else float
            self.aux = aux_arr.astype(aux_dtype, copy=False)

        if signal_names is None:
            self.signal_names = [f"ch_{i}" for i in range(self.signals.shape[1])]
        else:
            if len(signal_names) != self.signals.shape[1]:
                raise ValueError(
                    "signal_names length must match number of channels."
                )
            self.signal_names = list(signal_names)

        if aux_names is None:
            n_aux = 0 if self.aux is None else self.aux.shape[1]
            self.aux_names = [f"aux_{i}" for i in range(n_aux)]
        else:
            n_aux = 0 if self.aux is None else self.aux.shape[1]
            if len(aux_names) != n_aux:
                raise ValueError("aux_names length must match aux columns.")
            self.aux_names = list(aux_names)

    @property
    def shape(self):
        return self.signals.shape

    @property
    def n_channels(self):
        return int(self.signals.shape[1])

    @property
    def signal_len(self):
        return int(self.signals.shape[2])

    @property
    def n_aux(self):
        return 0 if self.aux is None else int(self.aux.shape[1])

    @property
    def total_features(self):
        return self.n_channels * self.signal_len + self.n_aux

    def __len__(self):
        return int(self.signals.shape[0])

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            idx = [int(idx)]  # preserve batch axis, including negative indices
        sub_sig = self.signals[idx]
        sub_aux = None if self.aux is None else self.aux[idx]
        return SignalBatch(
            sub_sig,
            aux=sub_aux,
            signal_names=self.signal_names,
            aux_names=self.aux_names if sub_aux is not None else None,
        )

    def with_aux(self, extra_aux, extra_names=None):
        """Return a new SignalBatch with extra_aux concatenated to aux."""
        extra = np.asarray(extra_aux)
        if extra.ndim == 1:
            extra = extra[:, None]
        if len(extra) != len(self):
            raise ValueError(
                f"extra_aux length ({len(extra)}) does not match signals ({len(self)})."
            )
        if extra_names is None:
            names = [f"aux_{self.n_aux + i}" for i in range(extra.shape[1])]
        else:
            if len(extra_names) != extra.shape[1]:
                raise ValueError("extra_names length must match extra_aux columns.")
            names = list(extra_names)

        if self.aux is None:
            merged_aux = extra
            merged_names = names
        else:
            merged_aux = np.hstack([self.aux, extra])
            merged_names = self.aux_names + names
        return SignalBatch(
            self.signals,
            aux=merged_aux,
            signal_names=self.signal_names,
            aux_names=merged_names,
        )
