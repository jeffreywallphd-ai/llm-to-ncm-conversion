"""Parameter-free, compute-matched earlier separation of the final Block8 pair."""

from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn

from ncm_lab.config.architecture import ANSWER_SEPARATION_MODES
from ncm_lab.embedded.geometry import attention_geometry


SCHEMA = "block8_early_answer_separation_v1"
CONDITIONS = ("intact", "sham", "exchange", "crossover", "folded")


def specification(mode):
    if mode not in ANSWER_SEPARATION_MODES:
        raise ValueError("a versioned tied or early answer geometry is required")
    return dict(schema=SCHEMA, mode=mode, canvas=8, split_after_block=8,
                corrected_blocks=[9, 23], separate_update=30, compact_cells=184,
                answer_row_layers=232, new_parameters=0, native_cache=False)


class EarlySeparation(nn.Module):
    """Carry two hidden children through the existing compact hierarchy."""

    def __init__(self, mode):
        super().__init__()
        self.spec = specification(mode)
        self._diagnostic = ContextVar("early_separation_diagnostic", default=None)
        self._observer = ContextVar("early_separation_observer", default=None)
        self._work = ContextVar("early_separation_work", default=None)

    def specification(self):
        return dict(self.spec, corrected_blocks=list(self.spec["corrected_blocks"]))

    @property
    def diagnostic_active(self):
        return self._diagnostic.get() is not None

    def current_mode(self):
        diagnostic = self._diagnostic.get()
        if diagnostic is None:
            return self.spec["mode"]
        if self.training or torch.is_grad_enabled():
            raise ValueError("answer-geometry interventions require frozen inference")
        if diagnostic["condition"] == "folded":
            return None
        if diagnostic["condition"] == "crossover":
            return "early_v1" if self.spec["mode"] == "tied_v1" else "tied_v1"
        return self.spec["mode"]

    @contextmanager
    def diagnostic(self, condition="intact", observer=None):
        if (self.training or torch.is_grad_enabled() or self.diagnostic_active
                or condition not in CONDITIONS or (observer is not None and not callable(observer))):
            raise ValueError("an unnested frozen answer-geometry intervention is required")
        token = self._diagnostic.set(dict(condition=condition, observer=observer))
        try:
            yield
        finally:
            self._diagnostic.reset(token)

    @contextmanager
    def observation(self, observer):
        if self._observer.get() is not None or not callable(observer):
            raise ValueError("one answer-pair observer is supported")
        token = self._observer.set(observer)
        try:
            yield
        finally:
            self._observer.reset(token)

    @contextmanager
    def work_observation(self, observer):
        if self._work.get() is not None or not callable(observer):
            raise ValueError("one bounded answer-geometry work observer is supported")
        token = self._work.set(observer)
        try:
            yield
        finally:
            self._work.reset(token)

    def begin_canvas(self, batch, prompt_positions):
        observer = self._work.get()
        if observer is not None:
            observer(batch, prompt_positions, self.current_mode(), torch.is_grad_enabled())

    def finish_canvas(self, trace):
        original = [4] * 12 + [5] * 4 + [6] * 4 + [7] * 3 + [8] * 13
        carried = [4] * 8 + [5] * 4 + [6] * 4 + [7] * 4 + [8] * 16
        expected = original if self.current_mode() is None else carried
        if [entry["answer_positions"] for entry in trace] != expected:
            raise ValueError("the actual original-layer row geometry differs from its registered schedule")

    @staticmethod
    def split(answer):
        if answer.ndim != 3 or answer.shape[1] != 4:
            raise ValueError("the split follows eight original four-row layers")
        return torch.cat((answer, answer[:, -1:]), dim=1)

    @staticmethod
    def fold(answer):
        if answer.ndim != 3 or not 5 <= answer.shape[1] <= 8:
            raise ValueError("the carried pair requires five through eight physical rows")
        # Retain FP64 for algebraic qualification and use FP32 for deployment.
        accumulation = torch.float64 if answer.dtype == torch.float64 else torch.float32
        pair = answer[:, -2:].to(accumulation)
        mean = (0.5 * pair[:, :1] + 0.5 * pair[:, 1:]).to(answer.dtype)
        return torch.cat((answer[:, :-2], mean), dim=1)

    def attention(self, prompt_mask, rows, dtype, mode):
        if mode not in ANSWER_SEPARATION_MODES or not 5 <= rows <= 8:
            raise ValueError("the corrected attention needs the registered physical split")
        mask, positions = attention_geometry(prompt_mask, rows - 1, 8, dtype)
        order = torch.cat((torch.arange(mask.shape[-1], device=mask.device),
                           torch.tensor([mask.shape[-1] - 1], device=mask.device)))
        mask = mask.index_select(-2, order).index_select(-1, order)
        positions = positions.index_select(-1, order)
        if mode == "early_v1":
            positions = torch.cat((positions[:, :-1], prompt_mask.sum(1)[:, None] + 7), dim=1)
        # The BF16 value equals the registered FP32-to-BF16 rounding. Keeping
        # the algebraic value in FP64 supports independent numerical null tests.
        precision = torch.float64 if dtype == torch.float64 else torch.float32
        bias = torch.tensor(-math.log(2.0), dtype=precision, device=mask.device).to(dtype)
        mask[:, :, prompt_mask.shape[1]:, -2:] += bias
        return mask, positions

    def before_full_resolution(self, answer, compact):
        if answer.ndim != 3 or answer.shape[1] != 8:
            raise ValueError("update thirty receives eight actual hidden rows")
        diagnostic = self._diagnostic.get()
        condition = "intact" if diagnostic is None else diagnostic["condition"]
        before = answer[:, -2:]
        if condition in ("sham", "exchange"):
            order = [-1, -2] if condition == "exchange" else [-2, -1]
            answer = torch.cat((answer[:, :-2], answer[:, order]), dim=1)
        observers = [self._observer.get(), None if diagnostic is None else diagnostic["observer"]]
        for observer in observers:
            if observer is not None:
                observer(dict(condition=condition, mode=self.current_mode(),
                              before=before.detach().clone(), after=answer[:, -2:].detach().clone(),
                              compact=compact.detach().clone()))
        return answer


def validate_geometry(model):
    module = getattr(model, "answer_separation", None)
    mode = getattr(getattr(model, "architecture", None), "answer_separation", None)
    if module is None:
        if mode is not None:
            raise ValueError("the serialized answer geometry needs its implementation")
    elif module.specification() != specification(mode):
        raise ValueError("the answer geometry differs from its architectural identity")
    return module


def require_unintervened(model):
    module = validate_geometry(model)
    if module is not None and module.diagnostic_active:
        raise ValueError("an intervened answer geometry cannot enter an export or recovery")
    state = getattr(model, "spatial_state", None)
    if state is not None and state.diagnostic_active:
        raise ValueError("a diagnostic spatial state cannot enter an export or recovery")
    slots = getattr(model, "slot_queries", None)
    if slots is not None and slots.diagnostic_active:
        raise ValueError("diagnostic slot queries cannot enter an export or recovery")
