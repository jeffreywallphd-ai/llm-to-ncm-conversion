"""Fixed loss-only readouts of existing cumulative hierarchy codes."""

from contextlib import contextmanager
from hashlib import sha256
import math

import torch
from torch.nn import functional as F

from .goal_state_targets import RESOLUTIONS, TAPS


def readout_basis():
    width = 384
    columns = torch.arange(width, dtype=torch.float64) + 0.5
    rows = torch.arange(1, 49, dtype=torch.float64)[:, None]
    basis = (math.sqrt(2 / width) * torch.cos(math.pi * rows * columns / width)).float()
    if not torch.allclose(basis @ basis.T, torch.eye(48), atol=1e-5, rtol=0):
        raise ValueError("fixed DCT readout rows must be orthonormal")
    return basis


def basis_identity(basis):
    if basis.shape != (48, 384) or basis.dtype != torch.float32 or basis.device.type != "cpu":
        raise ValueError("canonical CPU FP32 readout basis required")
    return sha256(basis.contiguous().numpy().tobytes()).hexdigest()


def readouts(codes, basis):
    if len(codes) != 16 or tuple(codes[index].shape for index in TAPS) != tuple(
        (1, size, 384) for size in RESOLUTIONS
    ):
        raise ValueError("actual 4/6/8 cumulative-code geometry required")
    normalized = [F.layer_norm(codes[index].float(), (384,), eps=1e-5) for index in TAPS]
    return [values @ basis.T for values in normalized], normalized


def relation_loss(codes, target, basis):
    logits, _ = readouts(codes, basis)
    logits[0] = logits[0].mean(1, keepdim=True)
    zero = sum(value.sum() * 0 for value in logits)
    if target is None or not target["eligible"]:
        return zero, dict(state_early=zero, state_middle=zero, state_late=zero)
    losses = []
    for predictions, depth in zip(logits, ("early", "middle", "late"), strict=True):
        operations = []
        for operation in target[depth]:
            fields = []
            for field in operation["fields"]:
                offset, count = field["offset"], field["count"]
                values = predictions[0, operation["slot"], offset:offset + count]
                if field["kind"] == "flags":
                    truth = values.new_tensor(field["value"])
                    fields.append(F.binary_cross_entropy_with_logits(values, truth) / math.log(2))
                elif field["kind"] == "class":
                    truth = torch.tensor([field["value"]], device=values.device)
                    fields.append(F.cross_entropy(values[None], truth) / math.log(count))
                else:
                    raise ValueError("unknown frozen relation field kind")
            operations.append(torch.stack(fields).mean())
        losses.append(torch.stack(operations).mean() if operations else zero)
    return torch.stack(losses).mean(), dict(zip(("state_early", "state_middle", "state_late"), losses, strict=True))


@contextmanager
def capture_native_codes(model):
    """Observe the prompt-only result without passing targets into its forward."""
    captured = {}

    def record(module, inputs, output):
        if captured or len(output.cumulative_codes) != 16:
            raise ValueError("one native prompt-only forward with sixteen cumulative codes required")
        captured["codes"] = output.cumulative_codes

    handle = model.register_forward_hook(record)
    try:
        yield captured
        if not captured:
            raise ValueError("the supervised native result was never observed")
    finally:
        handle.remove()
        captured.clear()
