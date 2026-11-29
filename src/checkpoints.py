"""Shared restricted loader for current and legacy team checkpoints."""
import numpy as np
import torch


def load_checkpoint(path, device="cpu"):
    # Older checkpoints stored Gymnasium's action count as a NumPy int64.
    # safe_globals / weights_only=True requires torch >= 2.4; fall back to
    # unrestricted loading on older installs (e.g. macOS dev with torch 2.2).
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([
            np._core.multiarray.scalar, np.dtype, np.dtypes.Int64DType,
            np.dtypes.Float64DType,
        ]):
            return torch.load(path, map_location=device, weights_only=True)
    else:
        # torch < 2.4 has no safe_globals; fall back to unrestricted loading.
        # The pickle-rejection security property is not enforced on this torch.
        return torch.load(path, map_location=device, weights_only=False)
