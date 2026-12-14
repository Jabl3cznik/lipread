"""Personal model files that hold only what tuning changed.

Tuning changes the last few encoder blocks (and maybe the decoder); the rest of the
model stays as downloaded. Saving only the changed tensors makes a profile's model
file a fraction of the full 1 GB, and loading lays them over the original model.
Older full-size files load the same way.
"""
import torch


def changed(state, original):
    """The entries of `state` that differ from `original` (all of them if no original)."""
    if original is None:
        return dict(state)
    return {k: v for k, v in state.items() if k not in original or _differs(v, original[k])}


def _differs(v, o):
    # Averaging runs and blending with the original change untouched tensors by rounding
    # only (about 1e-7 of their size); tuning moves a tensor far more than 1e-5.
    if v.shape != o.shape:
        return True
    if not v.is_floating_point():
        return not torch.equal(v, o)
    return bool((v - o).abs().max() > 1e-5 * (o.abs().max() + 1e-8))


def save(state, path, original):
    torch.save(changed(state, original), path)


def full(part, original):
    """A complete state dict: `original` with the saved entries laid over it."""
    out = dict(original)
    out.update(part)
    return out


def load_into(model, path):
    """Lay a saved personal model (changed tensors only, or a full one) over `model`."""
    part = torch.load(path, map_location="cpu", weights_only=False)
    bad = model.load_state_dict(part, strict=False).unexpected_keys
    if bad:
        raise ValueError(f"{path} does not fit this model (e.g. {bad[0]})")
    return part
