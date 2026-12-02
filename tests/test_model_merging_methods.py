import pytest
import torch
from torch import nn

from src.methods.model_merging import (
    BATCHNORM_POLICY,
    HEAD_POLICY,
    ModelMergingRecipe,
    MAGMAX_METHOD,
    MAGMAX_PAPER_SCALE,
    OPCM_METHOD,
    OPCM_PAPER_ALPHA,
    inspect_neural_merge_scope,
    merge_opcm_task_boundary,
    merge_magmax_task_boundary,
    merge_task_boundary,
    magmax_state,
    opcm_merge_task_vector,
    task_arithmetic_state,
    ties_state,
)
from src.models.ddinet_member import build_fixed_head_ddinet_member
from src.models.mfp_siamese_member import build_fixed_head_mfp_siamese_member
from src.models.tddi_paper_member import build_fixed_head_tddi_member
from src.methods.task_arithmetic import merge_task_arithmetic
from src.methods.ties import merge_ties


class TinyMergeModel(nn.Module):
    def __init__(self, *, batchnorm: bool = False):
        super().__init__()
        layers = [nn.Linear(2, 2, bias=False)]
        if batchnorm:
            layers.append(nn.BatchNorm1d(2))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(2, 6)

    def forward(self, values):
        return self.head(self.backbone(values))

    @property
    def classifier_head(self):
        return self.head


def _state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _expert(base, *, backbone_delta, rows):
    expert = {key: value.clone() for key, value in base.items()}
    expert["backbone.0.weight"].add_(torch.as_tensor(backbone_delta))
    for row, value in rows.items():
        expert["head.weight"][row].fill_(value)
        expert["head.bias"][row] = value + 0.5
    return expert


def test_paper_recipes_are_locked_without_merger_validation_tuning():
    arithmetic = ModelMergingRecipe.paper_task_arithmetic()
    ties = ModelMergingRecipe.paper_ties()
    assert arithmetic.manifest() == {
        "method": "task_arithmetic",
        "scale": 0.4,
        "density": None,
        "sign_election": None,
        "reduction": None,
        "source": "paper_fixed_recipe_no_merger_validation_tuning",
    }
    assert ties.scale == 1.0
    assert ties.density == 0.2
    assert ties.sign_election == "mass"
    assert ties.reduction == "disjoint_mean"
    opcm = ModelMergingRecipe.paper_opcm()
    assert opcm.method == OPCM_METHOD
    assert opcm.alpha == OPCM_PAPER_ALPHA
    assert opcm.manifest()["source"] == "paper_fixed_recipe_no_merger_validation_tuning"
    magmax = ModelMergingRecipe.paper_magmax()
    assert magmax.method == MAGMAX_METHOD
    assert magmax.scale == MAGMAX_PAPER_SCALE
    assert magmax.manifest()["source"] == "paper_fixed_recipe_no_merger_validation_tuning"
    base = {"weight": torch.zeros(5)}
    expert = {"weight": torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])}
    torch.testing.assert_close(
        merge_task_arithmetic(base, [expert], parameter_keys=["weight"])["weight"],
        0.4 * expert["weight"],
    )
    torch.testing.assert_close(
        merge_ties(base, [expert], parameter_keys=["weight"])["weight"],
        torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0]),
    )


def test_task_arithmetic_merges_backbone_and_stitches_owned_head_rows():
    model = TinyMergeModel()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    base = _state(model)
    expert_1 = _expert(base, backbone_delta=[[1.0, 2.0], [3.0, 4.0]], rows={2: 12.0, 3: 13.0})
    expert_2 = _expert(base, backbone_delta=[[2.0, 1.0], [-1.0, 3.0]], rows={4: 24.0, 5: 25.0})
    result = merge_task_boundary(
        model,
        base_state=base,
        experts_by_task={1: expert_1, 2: expert_2},
        rows_by_task={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        train_sample_counts_by_task={0: 20, 1: 10, 2: 5},
        upto_task_id=2,
        recipe=ModelMergingRecipe.paper_task_arithmetic(),
    )
    expected = 0.4 * torch.tensor([[3.0, 3.0], [2.0, 7.0]])
    torch.testing.assert_close(result.state_dict["backbone.0.weight"], expected)
    torch.testing.assert_close(result.state_dict["head.weight"][:2], base["head.weight"][:2])
    assert torch.equal(result.state_dict["head.weight"][2], expert_1["head.weight"][2])
    assert torch.equal(result.state_dict["head.weight"][5], expert_2["head.weight"][5])
    assert result.audit["future_experts_used"] is False
    assert result.audit["head_policy"] == HEAD_POLICY


def test_ties_trim_elect_mass_and_disjoint_mean():
    base = {
        "weight": torch.zeros(5),
        "untouched": torch.tensor([7.0]),
    }
    expert_1 = {
        "weight": torch.tensor([10.0, 4.0, -3.0, 2.0, 1.0]),
        "untouched": base["untouched"].clone(),
    }
    expert_2 = {
        "weight": torch.tensor([-6.0, 5.0, -2.0, -4.0, 0.5]),
        "untouched": base["untouched"].clone(),
    }
    merged = ties_state(base, [expert_1, expert_2], keys=["weight"], density=1.0, scale=1.0)
    # Mass elects + at indices 0/1, - at 2/3, and + at 4.
    torch.testing.assert_close(merged["weight"], torch.tensor([10.0, 4.5, -2.5, -4.0, 0.75]))
    torch.testing.assert_close(merged["untouched"], base["untouched"])

    trimmed = ties_state(base, [expert_1, expert_2], keys=["weight"])
    # Paper density 20% retains exactly one largest-magnitude coordinate per expert.
    torch.testing.assert_close(trimmed["weight"], torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0]))


def test_opcm_projection_is_finite_and_adaptively_scaled():
    pretrained = {"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}
    previous = {"weight": torch.eye(2), "bias": torch.ones(2)}
    task = {"weight": torch.ones(2, 2), "bias": torch.full((2,), 2.0)}
    merged, lambda_t, audit = opcm_merge_task_vector(
        pretrained,
        previous,
        task,
        keys=("weight", "bias"),
        previous_lambda=1.0,
        average_task_vector_norm=2.0,
        alpha=0.5,
    )
    assert lambda_t > 0
    assert audit["projected_linear_layer_count"] == 1
    assert all(bool(torch.isfinite(value).all()) for value in merged.values())
    assert not torch.equal(merged["weight"], task["weight"])


def test_magmax_selects_maximum_absolute_task_vector_entry():
    pretrained = {"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}
    task0 = {"weight": torch.tensor([[1.0, -4.0], [2.0, 0.5]]), "bias": torch.tensor([1.0, -3.0])}
    task1 = {"weight": torch.tensor([[-3.0, 2.0], [5.0, -0.25]]), "bias": torch.tensor([2.0, 4.0])}
    merged, audit = magmax_state(
        pretrained,
        [task0, task1],
        keys=("weight", "bias"),
        scale=0.5,
    )
    torch.testing.assert_close(
        merged["weight"],
        torch.tensor([[-1.5, -2.0], [2.5, 0.25]]),
    )
    torch.testing.assert_close(merged["bias"], torch.tensor([1.0, 2.0]))
    assert audit["selection"] == "elementwise_maximum_absolute_task_vector"


def test_magmax_boundary_accepts_sequential_head_checkpoints_and_stitches_rows():
    model = TinyMergeModel()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    pretrained = _state(model)
    task0 = _expert(pretrained, backbone_delta=[[1.0, 0.0], [0.0, 1.0]], rows={0: 10.0, 1: 11.0})
    # A sequential task-1 checkpoint keeps task-0 head rows and updates only
    # its own rows, while the backbone continues from task 0.
    task1 = {key: value.clone() for key, value in task0.items()}
    task1["backbone.0.weight"].add_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    task1["head.weight"][2].fill_(12.0)
    task1["head.weight"][3].fill_(13.0)
    task1["head.bias"][2] = 12.5
    task1["head.bias"][3] = 13.5
    result = merge_magmax_task_boundary(
        model,
        pretrained_state=pretrained,
        task_states_by_task={0: task0, 1: task1},
        rows_by_task={0: [0, 1], 1: [2, 3]},
        train_sample_counts_by_task={0: 20, 1: 10},
        upto_task_id=1,
        recipe=ModelMergingRecipe.paper_magmax(),
    )
    assert result.audit["future_experts_used"] is False
    assert torch.equal(result.state_dict["head.weight"][0], task0["head.weight"][0])
    assert torch.equal(result.state_dict["head.weight"][2], task1["head.weight"][2])


def test_opcm_boundary_stitches_task_zero_head_and_reports_causal_audit():
    model = TinyMergeModel()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    pretrained = _state(model)
    task0 = _expert(pretrained, backbone_delta=[[1.0, 0.0], [0.0, 1.0]], rows={0: 10.0, 1: 11.0})
    task1 = _expert(pretrained, backbone_delta=[[0.0, 1.0], [1.0, 0.0]], rows={2: 12.0, 3: 13.0})
    result = merge_opcm_task_boundary(
        model,
        pretrained_state=pretrained,
        previous_state=task0,
        task_state=task1,
        task_states_by_task={0: task0, 1: task1},
        rows_by_task={0: [0, 1], 1: [2, 3]},
        train_sample_counts_by_task={0: 20, 1: 10},
        task_vector_norms_by_task={0: 2.0, 1: 2.0},
        upto_task_id=1,
        previous_lambda=1.0,
        recipe=ModelMergingRecipe.paper_opcm(),
    )
    assert result.lambda_t > 0
    assert result.audit["future_experts_used"] is False
    assert result.audit["projection"]["projected_linear_layer_count"] == 1
    assert torch.equal(result.state_dict["head.weight"][0], task0["head.weight"][0])
    assert torch.equal(result.state_dict["head.weight"][2], task1["head.weight"][2])


def test_opcm_task0_base_has_no_task0_vector_and_scales_over_later_tasks():
    model = TinyMergeModel()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    task0 = _expert(_state(model), backbone_delta=[[1.0, 0.0], [0.0, 1.0]], rows={0: 10.0, 1: 11.0})
    task1 = _expert(task0, backbone_delta=[[0.0, 2.0], [0.0, 0.0]], rows={2: 12.0, 3: 13.0})
    common = dict(
        pretrained_state=task0,
        rows_by_task={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        recipe=ModelMergingRecipe.paper_opcm(),
        task0_is_base=True,
    )
    # Boundary 1: the previous merged model is the base itself, so OPCM adds
    # the whole first task vector and lambda stays 1.
    first = merge_opcm_task_boundary(
        model, previous_state=task0, task_state=task1, task_states_by_task={0: task0, 1: task1},
        train_sample_counts_by_task={0: 20, 1: 10}, task_vector_norms_by_task={1: 2.0},
        upto_task_id=1, previous_lambda=1.0, **common,
    )
    assert first.lambda_t == pytest.approx(1.0)
    torch.testing.assert_close(first.state_dict["backbone.0.weight"], task1["backbone.0.weight"])
    assert first.audit["pretrained_reference"] == "task0_expert"
    assert set(first.audit["task_vector_norms_by_task"]) == {"1"}
    assert torch.equal(first.state_dict["head.weight"][0], task0["head.weight"][0])
    assert torch.equal(first.state_dict["head.weight"][2], task1["head.weight"][2])
    with pytest.raises(ValueError, match="task vectors"):
        merge_opcm_task_boundary(
            model, previous_state=task0, task_state=task1, task_states_by_task={0: task0, 1: task1},
            train_sample_counts_by_task={0: 20, 1: 10}, task_vector_norms_by_task={0: 0.0, 1: 2.0},
            upto_task_id=1, previous_lambda=1.0, **common,
        )
    task2 = _expert(task0, backbone_delta=[[0.0, 0.0], [3.0, 0.0]], rows={4: 14.0, 5: 15.0})
    second = merge_opcm_task_boundary(
        model, previous_state=first.state_dict, task_state=task2,
        task_states_by_task={0: task0, 1: task1, 2: task2},
        train_sample_counts_by_task={0: 20, 1: 10, 2: 10}, task_vector_norms_by_task={1: 2.0, 2: 3.0},
        upto_task_id=2, previous_lambda=first.lambda_t, **common,
    )
    assert second.audit["projection"]["average_task_vector_norm"] == pytest.approx(2.5)
    assert torch.equal(second.state_dict["head.weight"][4], task2["head.weight"][4])


def test_magmax_task0_base_selects_over_later_task_vectors_only():
    model = TinyMergeModel()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    task0 = _expert(_state(model), backbone_delta=[[1.0, 0.0], [0.0, 1.0]], rows={0: 10.0, 1: 11.0})
    # Sequential checkpoints: task 1 starts from task 0, task 2 from task 1.
    task1 = _expert(task0, backbone_delta=[[0.0, 2.0], [0.0, -1.0]], rows={2: 12.0, 3: 13.0})
    task2 = _expert(task1, backbone_delta=[[0.0, -3.0], [0.0, 0.0]], rows={4: 14.0, 5: 15.0})
    common = dict(pretrained_state=task0, rows_by_task={0: [0, 1], 1: [2, 3], 2: [4, 5]},
                  recipe=ModelMergingRecipe.paper_magmax(), task0_is_base=True)
    first = merge_magmax_task_boundary(
        model, task_states_by_task={0: task0}, train_sample_counts_by_task={0: 20}, upto_task_id=0, **common)
    assert torch.equal(first.state_dict["backbone.0.weight"], task0["backbone.0.weight"])
    assert first.audit["pretrained_reference"] == "task0_expert"
    assert first.audit["selection"]["task_count"] == 0
    second = merge_magmax_task_boundary(
        model, task_states_by_task={0: task0, 1: task1, 2: task2},
        train_sample_counts_by_task={0: 20, 1: 10, 2: 10}, upto_task_id=2, **common)
    # tau_1 = [[0, 2], [0, -1]], tau_2 = [[0, -1], [0, -1]]: entry-wise largest
    # magnitude is [[0, 2], [0, -1]] (ties keep the earlier task); scale 0.5.
    expected = task0["backbone.0.weight"] + MAGMAX_PAPER_SCALE * torch.tensor([[0.0, 2.0], [0.0, -1.0]])
    torch.testing.assert_close(second.state_dict["backbone.0.weight"], expected)
    assert set(second.audit["selection"]["selected_parameter_counts_by_task"]) == {"1", "2"}
    assert torch.equal(second.state_dict["head.weight"][0], task0["head.weight"][0])
    assert torch.equal(second.state_dict["head.weight"][4], task2["head.weight"][4])


def test_batchnorm_moments_use_weighted_total_variance_without_samples():
    model = TinyMergeModel(batchnorm=True)
    base = _state(model)
    expert = _state(model)
    base["backbone.1.running_mean"] = torch.tensor([0.0, 2.0])
    base["backbone.1.running_var"] = torch.tensor([1.0, 4.0])
    base["backbone.1.num_batches_tracked"] = torch.tensor(3)
    expert["backbone.1.running_mean"] = torch.tensor([4.0, 6.0])
    expert["backbone.1.running_var"] = torch.tensor([9.0, 16.0])
    expert["backbone.1.num_batches_tracked"] = torch.tensor(2)
    result = merge_task_boundary(
        model,
        base_state=base,
        experts_by_task={1: expert},
        rows_by_task={0: [0, 1, 2], 1: [3, 4, 5]},
        train_sample_counts_by_task={0: 3, 1: 1},
        upto_task_id=1,
        recipe=ModelMergingRecipe.paper_task_arithmetic(),
    )
    mean = torch.tensor([1.0, 3.0])
    second = 0.75 * (base["backbone.1.running_var"] + base["backbone.1.running_mean"].square())
    second += 0.25 * (expert["backbone.1.running_var"] + expert["backbone.1.running_mean"].square())
    torch.testing.assert_close(result.state_dict["backbone.1.running_mean"], mean)
    torch.testing.assert_close(result.state_dict["backbone.1.running_var"], second - mean.square())
    assert int(result.state_dict["backbone.1.num_batches_tracked"]) == 5
    assert result.audit["batchnorm_policy"] == BATCHNORM_POLICY
    assert result.audit["batchnorm_uses_stored_samples"] is False


def test_three_backbones_have_expected_neural_only_merge_scopes():
    tddi = build_fixed_head_tddi_member(input_dim=4, hidden_dims=(8, 6), dropout=0.0)
    ddinet = build_fixed_head_ddinet_member(input_dim=8, hidden_dims=(7, 6, 5, 4), dropout=0.0)
    mfp = build_fixed_head_mfp_siamese_member(
        drug_input_dim=4,
        encoder_hidden_dim=6,
        drug_latent_dim=3,
        classifier_hidden_dim=5,
        dropout=0.0,
    )
    tddi_scope = inspect_neural_merge_scope(tddi)
    ddinet_scope = inspect_neural_merge_scope(ddinet)
    mfp_scope = inspect_neural_merge_scope(mfp)
    assert tddi_scope.head_weight_key == "head.weight"
    assert not tddi_scope.batchnorm
    assert len(ddinet_scope.batchnorm) == 4
    assert len(mfp_scope.batchnorm) == 3
    for scope in (tddi_scope, ddinet_scope, mfp_scope):
        assert "head.weight" not in scope.backbone_parameter_keys
        assert "head.bias" not in scope.backbone_parameter_keys
        assert all("running_" not in key for key in scope.backbone_parameter_keys)


def test_boundary_rejects_future_or_missing_experts_and_overlapping_head_rows():
    model = TinyMergeModel()
    base = _state(model)
    expert = _state(model)
    kwargs = dict(
        model=model,
        base_state=base,
        rows_by_task={0: [0, 1], 1: [1, 2]},
        train_sample_counts_by_task={0: 1, 1: 1},
        upto_task_id=1,
        recipe=ModelMergingRecipe.paper_task_arithmetic(),
    )
    with pytest.raises(ValueError, match="exactly the already-seen experts"):
        merge_task_boundary(experts_by_task={1: expert, 2: expert}, **kwargs)
    with pytest.raises(ValueError, match="multiple owners"):
        merge_task_boundary(experts_by_task={1: expert}, **kwargs)

    isolated_rows = {0: [0, 1, 2], 1: [3, 4, 5]}
    expert["head.weight"][0].add_(1)
    with pytest.raises(ValueError, match="non-owned head weight"):
        merge_task_boundary(
            model=model,
            base_state=base,
            experts_by_task={1: expert},
            rows_by_task=isolated_rows,
            train_sample_counts_by_task={0: 1, 1: 1},
            upto_task_id=1,
            recipe=ModelMergingRecipe.paper_task_arithmetic(),
        )


def test_arithmetic_and_ties_reject_nonfloating_or_incompatible_states():
    base = {"weight": torch.zeros(2), "counter": torch.tensor(0)}
    expert = {"weight": torch.ones(2), "counter": torch.tensor(1)}
    with pytest.raises(TypeError, match="floating-point"):
        task_arithmetic_state(base, [expert], keys=["counter"])
    with pytest.raises(ValueError, match="tensor contract mismatch"):
        ties_state(base, [{"weight": torch.ones(3), "counter": torch.tensor(1)}], keys=["weight"])
