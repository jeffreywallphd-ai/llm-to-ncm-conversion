"""Raw predictive bytes have atomic ownership and checked tensor geometry."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.predictive_state_cache import read_rows, save_rows


def owner(tmp_path):
    used = Counter()
    run = SimpleNamespace(path=tmp_path,
        storage=lambda count: used.update(storage=count),
        charge_logical=lambda count: used.update(writes=count),
        reserve=lambda key, count: used.update({key: count}))
    budget = SimpleNamespace(charge=lambda **amounts: used.update(amounts))
    return run, budget, used


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_immutable_tensor_wire_and_raw_identity_round_trip(tmp_path, dtype):
    run, budget, used = owner(tmp_path)
    tensor = torch.arange(32).reshape(4, 8).to(dtype)
    info = save_rows(run, tmp_path/"vectors.pt", tensor)
    actual = read_rows(info, budget)
    assert torch.equal(actual, tensor) and actual.dtype == dtype and not actual.requires_grad
    assert used["asset_read_bytes"] == info["wire_bytes"] and used["files"] == 1
    assert used["predictive_tensor_files"] == 1 and used["storage"] == used["writes"]
    assert used["writes"] >= info["wire_bytes"]
    with pytest.raises(ValueError, match="new predictive"):
        save_rows(run, tmp_path/"vectors.pt", tensor+1)
    assert torch.equal(read_rows(info, budget), tensor)


def test_changed_wire_bytes_and_forged_raw_identity_fail(tmp_path):
    run, budget, _ = owner(tmp_path)
    info = save_rows(run, tmp_path/"vectors.pt", torch.ones(2, 8, dtype=torch.bfloat16))
    forged = dict(info, raw_sha256="f"*64)
    with pytest.raises(ValueError, match="raw rows"):
        read_rows(forged, budget)
    path = Path(info["tensor"]["manifest"])
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="immutable bytes"):
        read_rows(info, budget)


def test_tensor_shape_support_and_owner_bounds_fail_before_unbounded_read(tmp_path):
    run, budget, used = owner(tmp_path)
    with pytest.raises(ValueError, match="owned attempt"):
        save_rows(run, tmp_path.parent/"escaped-predictive.pt", torch.ones(2, 8))
    info = save_rows(run, tmp_path/"vectors.pt", torch.ones(2, 8, dtype=torch.bfloat16))
    before = used.copy()
    with pytest.raises(ValueError, match="geometry"):
        read_rows(dict(info, shape=[33011, 4096]), budget)
    assert used == before
    with pytest.raises(ValueError, match="geometry"):
        read_rows(dict(info, shape=[1, 16]), budget)
    assert used == before
    with pytest.raises(ValueError, match="raw rows"):
        read_rows(dict(info, shape=[1, 16], row_stride_bytes=32), budget)
    with pytest.raises(ValueError):
        save_rows(run, tmp_path/"grad.pt", torch.ones(2, 8, requires_grad=True))
    with pytest.raises(ValueError):
        save_rows(run, tmp_path/"nonfinite.pt", torch.full((2, 8), float("nan")))


def test_symlink_tensor_owner_is_rejected(tmp_path):
    run, budget, _ = owner(tmp_path)
    info = save_rows(run, tmp_path/"vectors.pt", torch.ones(2, 8, dtype=torch.bfloat16))
    alias = tmp_path/"alias.pt"
    alias.symlink_to(tmp_path/"vectors.pt")
    changed = dict(info, tensor=dict(info["tensor"], manifest=str(alias)))
    with pytest.raises(ValueError, match="regular-file"):
        read_rows(changed, budget)
