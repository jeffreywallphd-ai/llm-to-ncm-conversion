"""Quarter and category records preserve local probes and mixed-update scope."""

from types import SimpleNamespace
import json

import pytest

from ncm_lab.block8.predictive_state_analysis import training_summary
from ncm_lab.block8.predictive_state_targets import CATEGORIES


def trace(root, *, corrupted_probe=False):
    path = root/"attempts/train_trajctx/fixture/metrics.jsonl"
    path.parent.mkdir(parents=True)
    with path.open("w") as stream:
        for step in range(1, 1281):
            quarter = (step-1)//320
            views = []
            for name in CATEGORIES:
                predictive = dict(category=name, role="trajctx", supported=2,
                                  contextual=[.1, .2], average=[.3, .4])
                if step % 320 == 1 or corrupted_probe and step == 2:
                    predictive["gradient_probe"] = dict(quarter=quarter, interface="post_final_norm_pre_head")
                views.append(dict(predictive_state=predictive))
            views.extend([{}]*4)
            value = dict(step=step, gradient_clip_factor=.5, gradient_norm=2.,
                spatial_state_training=dict(views=views, parameter_update=dict(by_group=dict(
                    slot_queries=dict(intended_fp32_l2=.1, stored_parameter_l2=.05)))))
            stream.write(json.dumps(value)+"\n")


def test_category_quarter_summary_retains_all_sixteen_local_probe_owners(tmp_path):
    trace(tmp_path)
    plan = dict(predictive_state=dict(teacher_census=dict(by_category={name: dict(labels=2560) for name in CATEGORIES})))
    value = training_summary(SimpleNamespace(root=tmp_path), plan, "trajctx",
                             SimpleNamespace(charge=lambda **_work: None))
    assert value["local_gradient_probes"] == len(value["categories_and_quarters"]) == 16
    assert value["labels_by_category"] == dict.fromkeys(CATEGORIES, 2560)
    for row in value["categories_and_quarters"]:
        assert row["labels"] == 640 and row["views"] == 320
        assert row["updates_containing_category"] == row["clipped_updates"] == 320
        assert row["mean_supported_context_loss"] == pytest.approx(.15)
        assert row["mean_supported_average_loss"] == pytest.approx(.35)
        assert row["mean_whole_update_changes"]["slot_queries"]["stored_parameter_l2"] == pytest.approx(.05)
    assert "whole mixed update" in value["update_attribution"]


def test_duplicate_local_probe_is_rejected(tmp_path):
    trace(tmp_path, corrupted_probe=True)
    with pytest.raises(ValueError, match="repeated or moved"):
        training_summary(SimpleNamespace(root=tmp_path), {}, "trajctx", SimpleNamespace(charge=lambda **_work: None))
