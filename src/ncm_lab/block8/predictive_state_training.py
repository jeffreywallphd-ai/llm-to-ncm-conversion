"""Loss-only predictive supervision with an unchanged native forward contract."""

from contextlib import contextmanager

import torch

from .predictive_state_targets import CATEGORIES, ROLES, state_losses
from .short_goal_training import observation as original_observation


def category(row, draw):
    return draw.get("operation", {}).get("code") or (
        row["family"] if draw["pool"] == "copy" else draw["pool"])


def gradient_probe(states, text, contextual, average):
    """Compare losses at their shared final-state interface without parameter grads."""
    values = (text, contextual.mean(), average.mean())
    gradients = [torch.autograd.grad(value, states, retain_graph=True)[0].detach().float().flatten()
                 for value in values]
    norms = [float(value.norm()) for value in gradients]
    pairs = {}
    for name, index in (("context", 1), ("average", 2)):
        pairs[name] = dict(norm=norms[index], ratio_to_ce=norms[index]/norms[0] if norms[0] else None,
                           cosine_to_ce=float(torch.dot(gradients[0], gradients[index]))/(norms[0]*norms[index])
                           if norms[0]*norms[index] else None)
    return dict(interface="post_final_norm_pre_head", ce_norm=norms[0],
                kernels=dict(existing_ce_graph_reused=True, head_backward=1, normalization_backward=2), **pairs)


def criterion(base, teacher, prototypes, mean, scale, role, coefficient, *, record=None):
    """Reference IDs and predictive vectors are consumed after native emission."""
    if role not in ROLES or coefficient not in (0., 1.):
        raise ValueError("a registered predictive role and qualified fixed coefficient are required")
    if teacher.requires_grad or prototypes.requires_grad:
        raise ValueError("predictive target vectors must remain frozen")

    def loss(head, states, labels, valid):
        text, extra, diagnostics = base(head, states, labels, valid)
        count = int(valid.sum())
        if (states.shape[:2] != (1, 8) or labels.shape != (1, 8) or valid.shape != labels.shape
                or count != teacher.shape[0] or count < 1
                or not bool(valid[0, :count].all()) or bool(valid[0, count:].any())
                or not torch.equal(valid, labels.ne(-100))):
            raise ValueError("every true supported output row must match its frozen predictive target")
        contextual, average = state_losses(states[0, :count], teacher, prototypes, mean, scale)
        chosen = contextual if role == "trajctx" else average
        # Returning the original extra directly makes the zero-coefficient gate
        # identical to the old loss, including its graph and arithmetic order.
        applied = extra if coefficient == 0 else extra+chosen.mean()
        observed = dict(predictive_context_loss=contextual.detach().mean(),
                        predictive_average_loss=average.detach().mean(),
                        predictive_applied_loss=(chosen.detach().mean()*coefficient))
        if record is not None:
            record(states, text, contextual, average, observed)
        return text, applied, dict(diagnostics, **observed)

    return loss


@contextmanager
def observation(run, context, row, draw, answer):
    """Preserve per-view CE observations and attach only train-only state targets."""
    with original_observation(run, context, row, draw, answer) as base:
        if category(row, draw) not in CATEGORIES:
            def unsupported(head, states, labels, valid):
                text, extra, diagnostics = base(head, states, labels, valid)
                zero = text.new_zeros(())
                return text, extra, dict(diagnostics, predictive_context_loss=zero,
                    predictive_average_loss=zero, predictive_applied_loss=zero)

            yield unsupported
            return
        spec = run.plan["predictive_state"]
        coefficient = getattr(context, "predictive_coefficient", spec["coefficient"])
        if (context.arm not in ROLES or spec["coefficient"] != 1.
                or row["split"] not in ("train", "shared", "long_train")
                or coefficient != 1. and run.name != "calibrate"):
            raise ValueError("fixed-dose predictive supervision requires its sealed training role")
        teacher, prototypes = context.predictive_targets.lookup(row, draw, answer)
        run.reserve("predictive_target_rows", len(answer))
        run.reserve("predictive_vector_elements", len(answer)*teacher.shape[-1]*24)
        run.reserve("predictive_scalar_operations", len(answer)*teacher.shape[-1]*96)

        def record(states, text, contextual, average, _observed):
            result = dict(
                category=category(row, draw), role=context.arm, supported=len(answer),
                contextual=contextual.detach().tolist(), average=average.detach().tolist())
            marker = [min(3, context.state["step"]*4//context.options.steps), category(row, draw)]
            samples = context.state.setdefault("predictive_gradient_samples", [])
            if marker not in samples:
                run.reserve("predictive_gradient_probes", 1)
                run.reserve("predictive_head_backward_applications", 1)
                run.reserve("predictive_normalization_backwards", 2)
                vocab, width = context.model.backbone.lm_head.weight.shape
                run.reserve("predictive_head_backward_macs", 2*states.shape[1]*width*vocab)
                run.reserve("predictive_head_loss_elements", states.shape[1]*vocab*32)
                run.reserve("predictive_gradient_probe_elements", states.numel()*48)
                run.reserve("predictive_vector_elements", states.numel()*48)
                run.reserve("predictive_scalar_operations", states.numel()*192)
                result["gradient_probe"] = dict(quarter=marker[0], **gradient_probe(
                    states, text, contextual, average))
                samples.append(marker)
            context.short_goal_views[-1]["predictive_state"] = result

        yield criterion(base, teacher, prototypes, context.predictive_targets.mean,
                        context.predictive_targets.scale, context.arm, coefficient, record=record)
