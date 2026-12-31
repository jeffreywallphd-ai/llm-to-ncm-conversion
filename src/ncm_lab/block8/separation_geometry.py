"""Observe actual native masks, rotary tensors and physical refinement states."""

from contextlib import contextmanager
import math

import torch


ORIGINAL_ROWS = [4] * 12 + [5] * 4 + [6] * 4 + [7] * 3 + [8] * 13
SPLIT_ROWS = [4] * 8 + [5] * 4 + [6] * 4 + [7] * 4 + [8] * 16


@contextmanager
def observed(model, run):
    """Record the admitted native traversal and ignore separate causal anchors."""
    if model.architecture.canvas != 8 or model.geometry_observer is not None:
        raise ValueError("one actual Block8 geometry witness is supported")
    packets, current, hooks = [], None, []

    @torch.no_grad()
    def begin(_model, args, kwargs):
        nonlocal current
        if current is not None:
            raise ValueError("geometry witnesses cannot nest native forwards")
        ids = args[0] if args else kwargs["prompt_input_ids"]
        mask = args[1] if len(args) > 1 else kwargs["prompt_attention_mask"]
        module = model.answer_separation
        mode = None if module is None else module.current_mode()
        slot_module = getattr(model, "slot_queries", None)
        dense = slot_module is not None and slot_module.dense()
        rows = [8]*36 if dense else ORIGINAL_ROWS if mode is None else SPLIT_ROWS
        batch, prompt = ids.shape
        run.reserve("geometry_canvases", batch)
        run.reserve("geometry_original_layers", 36 * batch)
        run.reserve("geometry_refinements", 32 * batch)
        run.reserve("geometry_mask_cells", batch * sum((prompt + count)**2 for count in rows))
        prompt_mask = mask.bool()
        allowed = prompt_mask[:, :, None] & prompt_mask[:, None, :] & torch.ones(
            prompt, prompt, device=ids.device, dtype=torch.bool).tril()[None]
        current = dict(mode=mode, dense=dense, rows=rows, prompt_mask=prompt_mask, allowed=allowed,
                       public=dict(mode=mode, batch=batch, prompt_positions=prompt,
                                   valid_prompt_lengths=prompt_mask.sum(1).cpu().tolist(), layers=[], updates=[]))

    def layer_observer(index):
        @torch.no_grad()
        def capture(_layer, args, kwargs):
            if current is None:
                return
            packet = current["public"]
            if index != len(packet["layers"]):
                raise ValueError("the actual original layers executed out of order")
            batch, prompt, rows = packet["batch"], packet["prompt_positions"], current["rows"][index]
            hidden, mask, ids = args[0], kwargs["attention_mask"], kwargs["position_ids"]
            if (list(hidden.shape[:2]) != [batch, prompt + rows]
                    or list(mask.shape) != [batch, 1, prompt + rows, prompt + rows]
                    or list(ids.shape) != [batch, prompt + rows]):
                raise ValueError("an actual original-layer tensor has stale physical geometry")
            split = current["mode"] is not None and 8 <= index <= 22
            coarse = rows - 1 if split else rows
            if current["dense"]:
                coarse = ORIGINAL_ROWS[index]
            offsets = [(8 * slot // coarse + 8 * (slot + 1) // coarse - 1) // 2 for slot in range(coarse)]
            widths = [8*(slot+1)//coarse-8*slot//coarse for slot in range(coarse)]
            if current["dense"]:
                offsets = [offset for offset, width in zip(offsets, widths, strict=True) for _ in range(width)]
            if split:
                offsets.append(7 if current["mode"] == "early_v1" else 6)
            lengths = current["prompt_mask"].sum(1)
            expected = torch.cat(((current["prompt_mask"].long().cumsum(1) - 1).clamp_min(0),
                                  lengths[:, None] + torch.tensor(offsets, device=ids.device)[None]), 1)
            if not torch.equal(ids, expected):
                raise ValueError("actual native position IDs differ from independent interval geometry")
            if (not torch.equal(mask[:, 0, :prompt, :prompt].isfinite(), current["allowed"])
                    or not bool(mask[:, :, :prompt, prompt:].isneginf().all())
                    or not torch.equal(mask[:, 0, prompt:, :prompt].isfinite(),
                                       current["prompt_mask"][:, None, :].expand(-1, rows, -1))):
                raise ValueError("the actual causal prompt or padding mask changed")
            source_allowed = current["prompt_mask"][:, None, :].expand(-1, rows, -1)
            if (not bool(mask[:, 0, :prompt, :prompt][current["allowed"]].eq(0).all())
                    or not bool(mask[:, 0, :prompt, :prompt][~current["allowed"]].isneginf().all())
                    or not bool(mask[:, 0, prompt:, :prompt][source_allowed].eq(0).all())
                    or not bool(mask[:, 0, prompt:, :prompt][~source_allowed].isneginf().all())):
                raise ValueError("a native prompt key has an unintended finite bias or masked value")
            expected_answer = torch.zeros_like(mask[:, :, prompt:, prompt:])
            if split:
                precision = torch.float64 if mask.dtype == torch.float64 else torch.float32
                expected_answer[..., -2:] = torch.tensor(-math.log(2), device=mask.device, dtype=precision).to(mask.dtype)
            if current["dense"]:
                biases = [-math.log(width) for width in widths for _ in range(width)]
                precision = torch.float64 if mask.dtype == torch.float64 else torch.float32
                expected_answer[:] = torch.tensor(biases, device=mask.device, dtype=precision).to(mask.dtype)
            if not torch.equal(mask[:, :, prompt:, prompt:], expected_answer):
                raise ValueError("the actual answer attention ignored or changed the child key correction")
            cosine, sine = kwargs["position_embeddings"]
            rotary = model.backbone.model.rotary_emb
            frequency = ids[:, prompt:, None].float() * rotary.inv_freq[None, None].float()
            angles = torch.cat((frequency, frequency), -1)
            expected_cos = (angles.cos() * rotary.attention_scaling).to(cosine.dtype)
            expected_sin = (angles.sin() * rotary.attention_scaling).to(sine.dtype)
            if (list(cosine.shape[:2]) != [batch, prompt + rows] or sine.shape != cosine.shape
                    or not torch.equal(cosine[:, prompt:], expected_cos) or not torch.equal(sine[:, prompt:], expected_sin)):
                raise ValueError("the actual rotary tensors differ from their independent answer positions")
            packet["layers"].append(dict(block=index + 1, physical_answer_rows=rows,
                                         mask_shape=list(mask.shape), position_shape=list(ids.shape),
                                         answer_offsets=offsets, rotary_shape=list(cosine.shape),
                                         last_pair_cosine=cosine[0, -2:, :4].float().cpu().tolist(),
                                         last_pair_sine=sine[0, -2:, :4].float().cpu().tolist(),
                                         prompt_causality_padding_and_key_bias_verified=True))
        return capture

    @torch.no_grad()
    def refinement(level, before, coarse, after, compact_before, compact_after, bridge):
        if current is None or level != len(current["public"]["updates"]):
            raise ValueError("the actual refinements executed outside their native order")
        slots = model.architecture.resolutions[level]
        carried = current["mode"] is not None and level < 29
        expected_after = slots + 1 if carried else slots
        expected_before = (5 if current["mode"] is not None else 4) if level == 0 else (
            current["public"]["updates"][-1]["physical_after"][1])
        if current["dense"]:
            expected_before = expected_after = 8
            if bridge is None or bridge.shape != coarse.shape:
                raise ValueError("a dense child update omitted its coarse pre-addition bridge")
        if (before.shape[1] != expected_before or coarse.shape[1] != slots or after.shape[1] != expected_after
                or compact_before.shape[1] != slots or compact_after.shape != compact_before.shape):
            raise ValueError("a real coarse, compact or carried-hidden update has the wrong row geometry")
        if carried and (bridge is None or not torch.equal(after[:, -2:], before[:, -2:] + bridge[:, -1:])):
            raise ValueError("an actual child lost its carried state or final pre-addition bridge")
        current["public"]["updates"].append(dict(
            update=level + 1, physical_before=list(before.shape), coarse_before=list(coarse.shape),
            physical_after=list(after.shape), compact_before=list(compact_before.shape),
            compact_after=list(compact_after.shape), carried_children=carried))

    @torch.no_grad()
    def finish(_model, _args, output):
        nonlocal current
        if current is None:
            return
        packet = current["public"]
        current = None
        if output is None:
            return
        if len(packet["layers"]) != 36 or len(packet["updates"]) != 32 or len(output.cumulative_codes) != 16:
            raise ValueError("the native witness omitted original layers, refinements or cumulative outputs")
        packet["cumulative_code_shapes"] = [list(code.shape) for code in output.cumulative_codes]
        packet["answer_row_layers"] = sum(row["physical_answer_rows"] for row in packet["layers"])
        packet["compact_cells"] = sum(row["compact_after"][1] for row in packet["updates"])
        packets.append(packet)

    try:
        model.geometry_observer = refinement
        hooks.append(model.register_forward_pre_hook(begin, with_kwargs=True))
        for index, layer in enumerate(model.backbone.model.layers):
            hooks.append(layer.register_forward_pre_hook(layer_observer(index), with_kwargs=True))
        hooks.append(model.register_forward_hook(finish, always_call=True))
        yield packets
    finally:
        for hook in hooks:
            hook.remove()
        model.geometry_observer = None
