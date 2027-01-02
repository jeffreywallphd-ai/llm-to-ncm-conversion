"""Unchanged objectives with per-view and per-slot practice observations."""

from contextlib import contextmanager

import torch

from ncm_lab.training.losses import chunked_ce


ARMS = ("direct", "short_goal", "causal")


def causal_arm(arm):
    return arm in ("causal", "causal_copy")


def selected_recovery_bytes(plan, arm):
    if "slot_queries" in plan:
        from .slot_query_training import SELECTED_BYTES, registered_arms

        arms = registered_arms(plan)
        sizes = plan["selected_recovery_bytes_by_arm"]
        if arm not in arms or sizes != dict.fromkeys(arms, SELECTED_BYTES):
            raise ValueError("both slot placements require their exact selected-state inventory")
        return sizes[arm]
    if "spatial_state" in plan:
        from .spatial_state_training import ARMS as STATE_ARMS, SELECTED_BYTES

        sizes = plan["selected_recovery_bytes_by_arm"]
        if arm not in STATE_ARMS or sizes != dict.fromkeys(STATE_ARMS, SELECTED_BYTES):
            raise ValueError("both spatial roles require their exact selected-state inventory")
        return sizes[arm]
    if "short_goal" in plan:
        sizes = plan.get("selected_recovery_bytes_by_arm", {})
        if (arm not in ARMS or set(sizes) != set(ARMS)
                or any(type(value) is not int or value <= 0 for value in sizes.values())):
            raise ValueError("every registered practice role requires its own finite selected recovery inventory")
        return sizes[arm]
    return plan.get("selected_recovery_bytes")


def record_view(run, context, row, draw, answer, head, states, labels, objective):
    run.reserve("diagnostic_head_applications", 1)
    with torch.no_grad():
        logits = head(states.detach()).float()
        predictions = logits.argmax(-1)[0, :len(answer)].tolist()
        errors = torch.nn.functional.cross_entropy(
            logits[0, :len(answer)], labels[0, :len(answer)], reduction="none").tolist()
    if len(predictions) != len(answer) or len(errors) != len(answer):
        raise ValueError("the actual diagnostic head changed its supported label length")
    context.short_goal_views.append(dict(id=row["id"], root=row["group_id"], family=row["family"],
        start=draw["start"], valid_positions=len(answer), true_parent_length=len(row["answer_ids"]),
        terminal=answer[-1] in run.plan["eos_ids"], operation=draw.get("operation"), objective=objective,
        predictions=predictions, correct=[a == b for a, b in zip(predictions, answer, strict=True)],
        ce_by_slot=errors))


@contextmanager
def observation(run, context, row, draw, answer):
    def criterion(head, states, labels, valid):
        loss = chunked_ce(head, states, labels, valid, context.options.head_chunk)
        record_view(run, context, row, draw, answer, head, states, labels, "native_ce")
        return loss, loss.new_zeros(()), {}

    yield criterion


def causal_observer(run, context, row, draw, answer):
    def capture(head, states, labels):
        record_view(run, context, row, draw, answer, head, states, labels, "causal_ce")

    return capture
