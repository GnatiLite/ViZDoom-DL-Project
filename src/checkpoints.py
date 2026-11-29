"""Shared restricted loader for current and legacy team checkpoints."""
import numpy as np
import torch


def load_checkpoint(path, device="cpu"):
    # Older checkpoints stored Gymnasium's action count as a NumPy int64.
    # Permit only its scalar/dtype constructors, never unrestricted pickle.
    with torch.serialization.safe_globals([
        np._core.multiarray.scalar, np.dtype, np.dtypes.Int64DType,
        np.dtypes.Float64DType,
    ]):
        return torch.load(path, map_location=device, weights_only=True)
