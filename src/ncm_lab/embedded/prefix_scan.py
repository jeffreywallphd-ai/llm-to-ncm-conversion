"""Parallel affine prefix computation on the eight pre-normalization states."""

from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "block8_parallel_affine_prefix_v1"
SEED = 20261226
CHANNELS = 128
ROUTES = ("local", "prefix")


def specification(route):
    if route not in ROUTES:
        raise ValueError("a registered local or prefix source route is required")
    return dict(schema=SCHEMA, route=route, channels=CHANNELS, slots=8,
                initialization_seed=SEED, placement="before_final_norm", precision="float32",
                reduction="balanced_adjacent_8_4_2_1", residual_scale=0.125)


def affine_scan(a, b):
    """Compose eight ordered diagonal affine maps in three parallel rounds."""
    if a.shape != b.shape or a.ndim != 4 or a.shape[-2] != 8:
        raise ValueError("eight affine maps per batch, receiver and channel are required")
    for _ in range(3):
        earlier_a, later_a = a[..., 0::2, :], a[..., 1::2, :]
        earlier_b, later_b = b[..., 0::2, :], b[..., 1::2, :]
        a, b = later_a * earlier_a, later_a * earlier_b + later_b
    return b.squeeze(-2)


class PrefixScan(nn.Module):
    def __init__(self, hidden_size, spec):
        super().__init__()
        if spec != specification(spec.get("route")) or hidden_size < 1:
            raise ValueError("the complete fixed affine-prefix specification is required")
        self.spec = dict(spec)
        self.hidden_size = hidden_size
        # Allocate and initialize privately in the registered order.
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(SEED)
            shapes = dict(Q=(CHANNELS, hidden_size), A=(CHANNELS, hidden_size),
                          B=(CHANNELS, hidden_size), E=(8, CHANNELS), F=(8, CHANNELS),
                          G=(8, CHANNELS), U=(CHANNELS, CHANNELS), V=(CHANNELS, CHANNELS),
                          Y=(CHANNELS, CHANNELS), Z=(CHANNELS, CHANNELS), O=(hidden_size, CHANNELS))
            for name, shape in shapes.items():
                value = torch.empty(shape, device="cpu", dtype=torch.float32)
                if name == "O":
                    nn.init.zeros_(value)
                elif name in ("E", "F", "G"):
                    nn.init.normal_(value, mean=0.0, std=0.02, generator=generator)
                else:
                    nn.init.xavier_uniform_(value, gain=1.0, generator=generator)
                self.register_parameter(name, nn.Parameter(value))
        self._diagnostic = ContextVar("prefix_scan_diagnostic", default=None)
        self._work = ContextVar("prefix_scan_work", default=None)
        self._stats = ContextVar("prefix_scan_stats", default=None)

    def _apply(self, fn, recurse=True):
        def preserve_fp32(value):
            destination = fn(value)
            return value.to(device=destination.device, dtype=torch.float32)

        return super()._apply(preserve_fp32, recurse=recurse)

    def specification(self):
        return dict(self.spec)

    @property
    def diagnostic_active(self):
        return self._diagnostic.get() is not None

    @contextmanager
    def diagnostic(self, *, mode="intact", source=None, observer=None):
        """Scope inference-only interventions outside the generator forward API."""
        if (self.training or torch.is_grad_enabled() or self.diagnostic_active
                or mode not in ("intact", "sham", "sibling", "magnitude", "local")
                or (mode in ("sham", "sibling", "magnitude")) != (source is not None)):
            raise ValueError("an unnested, frozen inference diagnostic is required")
        if source is not None and (source.ndim != 2 or source.shape[-1] != self.hidden_size
                                   or source.dtype != torch.float32 or source.requires_grad
                                   or not bool(source.isfinite().all())):
            raise ValueError("the diagnostic source must be a detached finite FP32 physical vector")
        token = self._diagnostic.set(dict(mode=mode, source=source, observer=observer))
        try:
            yield
        finally:
            self._diagnostic.reset(token)

    @contextmanager
    def work_observation(self, observer):
        if self._work.get() is not None:
            raise ValueError("affine-prefix work observations cannot nest")
        token = self._work.set(observer)
        try:
            yield
        finally:
            self._work.reset(token)

    @contextmanager
    def training_observation(self, observer):
        if self._stats.get() is not None or self.diagnostic_active:
            raise ValueError("affine-prefix training observations cannot nest with diagnostics")
        token = self._stats.set(observer)
        try:
            yield
        finally:
            self._stats.reset(token)

    def forward(self, hidden):
        if (hidden.ndim != 3 or hidden.shape[1:] != (8, self.hidden_size)
                or any(parameter.dtype != torch.float32 for parameter in self.parameters())):
            raise ValueError("eight actual hidden states and FP32 affine parameters are required")
        if self._work.get() is not None:
            self._work.get()(hidden.shape[0], self.training and torch.is_grad_enabled())
        diagnostic = self._diagnostic.get()
        route = self.spec["route"]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            value = hidden.float()
            rms = (value.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            x = value / rms
            source = x
            if diagnostic is not None:
                if diagnostic["observer"] is not None:
                    diagnostic["observer"](x.detach().clone())
                if diagnostic["mode"] == "local":
                    route = "local"
                if diagnostic["source"] is not None:
                    replacement = diagnostic["source"]
                    if replacement.shape != x[:, 6].shape or replacement.device != x.device:
                        raise ValueError("diagnostic source batch and device must match the physical slot")
                    source = torch.cat((x[:, :6], replacement[:, None], x[:, 7:]), dim=1)
            q = torch.tanh(F.linear(x, self.Q) + self.E)
            projected_a, projected_b = F.linear(source, self.A), F.linear(source, self.B)
            if route == "prefix":
                projected_a, projected_b = projected_a[:, None], projected_b[:, None]
            else:
                projected_a, projected_b = projected_a[:, :, None], projected_b[:, :, None]
            a = torch.sigmoid(math.log(3.0) + projected_a + self.F)
            b = (1.0 - a) * torch.tanh(projected_b + self.G)
            order = torch.arange(8, device=hidden.device)
            earlier = (order[None, :] < order[:, None])[None, :, :, None]
            a, b = torch.where(earlier, a, 1.0), torch.where(earlier, b, 0.0)
            state = affine_scan(a, b)
            features = F.silu(F.linear(q, self.U) + F.linear(state, self.V))
            features = features * torch.sigmoid(F.linear(q, self.Y) + F.linear(state, self.Z))
            residual = (rms / 8.0) * F.linear(features, self.O)
            if self._stats.get() is not None:
                learned_gates = a.detach().masked_select(earlier.expand_as(a))
                self._stats.get()(dict(relative_residual_rms=float((residual.detach().square().mean()
                                                                  / value.detach().square().mean().clamp_min(1e-12)).sqrt()),
                                       gate_low=int((learned_gates < 0.01).sum()),
                                       gate_high=int((learned_gates > 0.99).sum()), gate_values=learned_gates.numel()))
        return hidden + residual.to(hidden.dtype)
