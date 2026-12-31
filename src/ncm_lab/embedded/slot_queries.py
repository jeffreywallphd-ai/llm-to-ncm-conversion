"""Eight physical hidden rows with coarse geometry and learned child queries."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from .geometry import attention_geometry, intervals, resize


SCHEMA = "block8_slot_queries_v1"
MODES = ("early", "late")
CONDITIONS = ("intact", "sham", "zero", "reverse", "crossover", "folded")


def specification(mode, hidden_width=4096):
    if mode not in MODES or type(hidden_width) is not int or hidden_width < 1:
        raise ValueError("a registered slot-query mode and hidden width are required")
    return dict(schema=SCHEMA, mode=mode, canvas=8, initial_slots=4,
                hidden_width=hidden_width, late_update=30, rms_floor=1e-6,
                answer_row_layers=288, compact_cells=184, new_parameters=4*hidden_width,
                native_cache=False)


class SlotQueries(nn.Module):
    """Preserve coarse refinements while carrying independent child histories."""

    def __init__(self, spec):
        super().__init__()
        if not isinstance(spec, dict) or spec != specification(spec.get("mode"), spec.get("hidden_width")):
            raise ValueError("the complete versioned slot-query specification is required")
        self.spec = dict(spec)
        self.offsets = nn.Parameter(torch.zeros(4, spec["hidden_width"], dtype=torch.float32))
        self._diagnostic = ContextVar("slot_query_diagnostic", default=None)
        self._observer = ContextVar("slot_query_observer", default=None)
        self._work = ContextVar("slot_query_work", default=None)

    def specification(self):
        return dict(self.spec)

    def _apply(self, function, recurse=True):
        def preserve_fp32(value):
            destination = function(value)
            if value.is_floating_point() and destination.dtype != torch.float32:
                return value.to(device=destination.device, dtype=torch.float32)
            return destination
        return super()._apply(preserve_fp32, recurse=recurse)

    @property
    def diagnostic_active(self):
        return self._diagnostic.get() is not None

    def condition(self):
        condition = self._diagnostic.get()
        if condition is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("slot interventions require frozen inference")
        return "intact" if condition is None else condition

    def dense(self):
        return self.condition() != "folded"

    def mode(self):
        if self.condition() == "crossover":
            return "late" if self.spec["mode"] == "early" else "early"
        return self.spec["mode"]

    @contextmanager
    def diagnostic(self, condition="intact"):
        if (self.training or torch.is_grad_enabled() or self.diagnostic_active
                or condition not in CONDITIONS):
            raise ValueError("one registered frozen slot-query intervention is required")
        token = self._diagnostic.set(condition)
        try:
            yield
        finally:
            self._diagnostic.reset(token)

    @contextmanager
    def observation(self, observer):
        if self._observer.get() is not None or not callable(observer):
            raise ValueError("one slot-query observer is supported")
        token = self._observer.set(observer)
        try:
            yield
        finally:
            self._observer.reset(token)

    @contextmanager
    def work_observation(self, observer):
        if self._work.get() is not None or not callable(observer):
            raise ValueError("one slot-query work observer is supported")
        token = self._work.set(observer)
        try:
            yield
        finally:
            self._work.reset(token)

    def work(self, kind, **values):
        observer = self._work.get()
        if observer is not None:
            observer(dict(kind=kind, **values))

    def attention(self, prompt_mask, slots, dtype):
        if not 4 <= slots <= 8:
            raise ValueError("dense slots require four through eight coarse parents")
        mask, positions = attention_geometry(prompt_mask, slots, 8, dtype)
        left, right = intervals(8, slots, prompt_mask.device)
        widths = right-left
        parents = torch.repeat_interleave(torch.arange(slots, device=mask.device), widths, output_size=8)
        prompt = prompt_mask.shape[1]
        order = torch.cat((torch.arange(prompt, device=mask.device), prompt+parents))
        mask = mask.index_select(-2, order).index_select(-1, order)
        positions = positions.index_select(-1, order)
        precision = torch.float64 if dtype == torch.float64 else torch.float32
        correction = -widths.index_select(0, parents).to(precision).log().to(dtype)
        mask[:, :, prompt:, prompt:] += correction[None, None, None, :]
        self.work("attention", batch=prompt_mask.shape[0], prompt=prompt, slots=slots,
                  mask_elements=mask.numel())
        return mask, positions

    def mean(self, hidden, slots):
        if hidden.ndim != 3 or hidden.shape[1:] != (8, self.spec["hidden_width"]):
            raise ValueError("slot pooling requires eight actual hidden rows")
        precision = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        self.work("mean", elements=hidden.numel(), slots=slots)
        return resize(hidden.to(precision), slots, 8)

    def restore(self, before, mean, coarse, bridge, slots):
        if mean.shape[1] == slots:
            self.work("bridge", elements=before.numel(), slots=slots)
            return before + resize(bridge, 8, 8)
        precision = torch.float64 if before.dtype == torch.float64 else torch.float32
        self.work("transition", elements=before.numel(), source=mean.shape[1], destination=slots)
        difference = before.to(precision)-resize(mean, 8, 8)
        return (resize(coarse.to(precision), 8, 8)+difference).to(before.dtype)

    def port(self, hidden, site):
        if site not in ("entry", "late") or hidden.shape[1:] != (8, self.spec["hidden_width"]):
            raise ValueError("the two registered eight-row query ports are required")
        condition = self.condition()
        active_site = "entry" if self.mode() == "early" else "late"
        gate = int(site == active_site and condition not in ("zero", "folded"))
        precision = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        self.work("port", site=site, elements=hidden.numel(), gate=gate)
        scale = hidden.detach().to(precision).square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        signs = hidden.new_tensor([1., -1.]*4, dtype=precision)
        if condition == "reverse":
            signs = torch.cat((signs[:6], -signs[6:]))
        offset = self.offsets.to(precision).repeat_interleave(2, dim=0)*signs[:, None]
        result = (hidden.to(precision)+gate*scale*offset[None]).to(hidden.dtype)
        observer = self._observer.get()
        if observer is not None:
            observer(dict(site=site, mode=self.mode(), condition=condition, gate=gate,
                          before=hidden.detach(), after=result.detach(), scale=scale.detach()))
        work_observer = self._work.get()
        if result.requires_grad and work_observer is not None:
            elements = result.numel()
            def gradient_work(gradient):
                if gradient.numel() != elements:
                    raise ValueError("the slot-port gradient changed shape")
                work_observer(dict(kind="port_gradient", site=site, elements=elements, gate=gate))
                return gradient
            result.register_hook(gradient_work)
        return result

    def finish_canvas(self, trace):
        expected = [8]*36 if self.dense() else [4]*12+[5]*4+[6]*4+[7]*3+[8]*13
        if [row["answer_positions"] for row in trace] != expected:
            raise ValueError("actual slot-query layer geometry differs from its registered schedule")
