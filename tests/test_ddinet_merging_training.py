"""Small real-data-flow runs for DDINet, TDDI and MFP merging methods."""
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from tests.test_fold_training import data, tiny, cli
from src.data.ddinet_fingerprints import build_ddinet_fingerprint_cache
from src.data.morgan_fingerprints import MorganFingerprintConfig
from src.models.mfp_siamese_member import MFPSiameseMember, MFPSiameseMemberConfig, MFP_SIAMESE_SINGLETON_BN_POLICY
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing
from src.models.ddinet_member import DDINetMember, DDINetMemberConfig, DDINET_SINGLETON_BN_POLICY
from src.models.tddi_paper_member import TDDIPaperMember, TDDIPaperMemberConfig
from src.training import train_cil as engine
from src.training import model_merging_training as merging
from src.training import our_comparison
from src.training.model_merging_ensemble import build_ensemble
from src.training.replay_checkpoint import fold_state_digest


def check_head_logits(out, arms):
    """Kept final-task logits: one file per arm/member/split with consistent contents."""
    meta = json.loads((out / "head_logits" / "meta.json").read_text())
    assert meta["task"] == 7 and set(meta["arms"]) == set(arms)
    assert len(meta["files"]) == 6 * len(arms)
    for arm in arms:
        test_ids = None
        validation_ids = []
        for member in range(3):
            for split in ("validation", "test"):
                with np.load(out / "head_logits" / arm / f"member_{member}_{split}.npz") as kept:
                    assert kept["logits"].dtype == np.float16
                    assert kept["logits"].shape == (len(kept["labels"]), 178) == (len(kept["sample_ids"]), 178)
                    assert len(kept["class_ids"]) == len(kept["head_row_norm"]) == len(kept["head_bias"]) == 178
                    assert np.isfinite(kept["head_row_norm"]).all() and kept["train_class_count"].sum() > 0
                    if split == "test":
                        test_ids = kept["sample_ids"] if test_ids is None else test_ids
                        assert np.array_equal(test_ids, kept["sample_ids"])     # shared test set
                    else:
                        validation_ids.extend(kept["sample_ids"].tolist())
        assert len(validation_ids) == len(set(validation_ids))                 # disjoint folds
    _check_head_study(out, arms)


def _check_head_study(out, arms):
    """Stage 2 reads the real store; its baseline reproduces the packaged final-task CIL."""
    import shutil
    import pandas as pd
    from src.eval import head_study

    root = out.parent / "head_study_root"
    shutil.copytree(out, root / "results" / "run")
    head_study.main([str(root)])
    selected = pd.read_csv(root / "head_study" / "selected.csv")
    expected = {"run"} if len(arms) == 1 else {f"run/{arm}" for arm in arms}
    assert set(selected.run) == expected and len(selected) == len(expected) * len(head_study.METHODS)
    consistency = pd.read_csv(root / "head_study" / "consistency.csv")
    assert consistency.packaged_cil.notna().all() and len(consistency) == 2 * len(expected)
    assert (consistency.abs_difference <= head_study.FAIL_TOLERANCE).all()
    shutil.rmtree(root)


def check_features(out, arms, layout):
    """Kept final-model features: train/validation/test per member, logits reproduced from them."""
    import pandas as pd

    meta = json.loads((out / "features" / "meta.json").read_text())
    assert meta["kind"] == "ddi_cil_features_v1" and meta["layout"] == layout and set(meta["arms"]) == set(arms)
    assert len(meta["files"]) == 9 * len(arms) and len(meta["task_of_class"]) == 178
    for arm in arms:
        validation_ids, train_ids, test_ids = [], [], None
        for member in range(3):
            loaded = {}
            for split in ("train", "validation", "test"):
                with np.load(out / "features" / arm / f"member_{member}_{split}.npz") as kept:
                    loaded[split] = {key: kept[key] for key in kept.files}
                values = loaded[split]
                assert values["features"].dtype == np.float16 and values["features"].shape[0] == len(values["labels"])
                assert values["head_weight"].shape == (178, values["features"].shape[1])
                assert len(values["class_ids"]) == len(values["head_bias"]) == 178
                assert np.isin(values["labels"], values["class_ids"]).all()
            # The member's train folds and its validation fold are disjoint.
            assert not set(loaded["train"]["sample_ids"].tolist()) & set(loaded["validation"]["sample_ids"].tolist())
            validation_ids.extend(loaded["validation"]["sample_ids"].tolist())
            train_ids.append(len(loaded["train"]["labels"]))
            ids = loaded["test"]["sample_ids"]
            test_ids = ids if test_ids is None else test_ids
            assert np.array_equal(test_ids, ids)
        assert len(validation_ids) == len(set(validation_ids))
        assert min(train_ids) > len(validation_ids) / 3          # two train folds per member
    checks = pd.read_csv(out / "consistency_check.csv")
    features = checks[checks.check.str.startswith("features_")]
    assert features.ok.astype(bool).all()
    assert (features.check == "features_vs_forward_logits").sum() == 9 * len(arms)
    saved = "features_vs_saved_logits" if layout == "cl" else "features_vs_saved_probabilities"
    assert (features.check == saved).sum() == (6 if layout == "cl" else 3) * len(arms)
    # Stage 2c on the real store: the learned head on the kept features reproduces the run.
    from src.eval import ncm_study
    ncm_study.main([str(out), "--name", "run", "--device", "cpu"])
    selected = pd.read_csv(out / "ncm_selected.csv")
    assert len(selected) == 5 * len(arms)
    consistency = pd.read_csv(out / "ncm_consistency.csv")
    assert consistency.packaged_cil.notna().all() and len(consistency) == 2 * len(arms)
    assert (consistency.abs_difference <= ncm_study.FAIL_TOLERANCE).all()


def _check_diagnostics(root, *, arms, geometry, keep_logits=False, keep_features=False):
    """Run the post-hoc diagnostics on a finished output root and sanity-check them."""
    import pandas as pd
    from src.eval import diagnose_run

    archive = diagnose_run.main([str(root), "--device", "cpu", *(["--keep-logits"] if keep_logits else []),
                                 *(["--keep-features"] if keep_features else [])])
    out = root / "diagnostics"
    if keep_logits:
        check_head_logits(out, arms)
    else:
        assert not (out / "head_logits").exists()
    if keep_features:
        check_features(out, arms, "merging")
    else:
        assert not (out / "features").exists()
    with ZipFile(archive) as zipped:
        assert set(zipped.namelist()) == {
            "cil_til_balanced.csv", "old_new_f1.csv", "task_confusion.csv", "merging_ladder.csv",
            "task_head_norms.csv", "task_vector_geometry.csv", "consistency_check.csv", "SUMMARY.md"}
    summary = pd.read_csv(out / "cil_til_balanced.csv")
    assert set(summary.split) == {"validation", "test"}
    test = summary[summary.split == "test"]
    assert set(test.arm) == arms and sorted(test.task.unique()) == list(range(8))
    final = summary[summary.task == 7]
    assert (final.seen_classes == 178).all()
    assert (summary.til_macro_f1 >= 0).all() and (summary.til_macro_f1 <= 1).all()
    # A single task cannot be confused with another: TIL equals CIL at task 0.
    first = summary[summary.task == 0]
    assert (first.til_macro_f1 == first.cil_macro_f1).all()
    # Head balancing is available wherever a final checkpoint exists.
    assert final.balanced_macro_f1.notna().all()
    # Validation is out-of-fold: every development sample of the seen classes once.
    validation = summary[summary.split == "validation"]
    assert set(validation.arm) <= arms and (validation[validation.task == 7].samples
                                            > test[test.task == 7].samples.iloc[0]).all()
    consistency = pd.read_csv(out / "consistency_check.csv")
    assert consistency.ok.astype(bool).all()
    assert {"recomputed_vs_saved_probability", "cil_vs_packaged_macro_f1"} <= set(consistency.check)
    ladder = pd.read_csv(out / "merging_ladder.csv")
    merged = ladder.merge(summary, on=["split", "arm", "task"])
    np.testing.assert_allclose(merged.d_merged_cil, merged.cil_macro_f1)
    np.testing.assert_allclose(merged.b_merged_til, merged.til_macro_f1)
    # At task 0 the stitched "experts" are expert 0 alone, so a and c coincide.
    assert (ladder[ladder.task == 0].a_expert_til == ladder[ladder.task == 0].c_experts_cil).all()
    assert set(ladder.split) == {"validation", "test"}
    head = pd.read_csv(out / "task_head_norms.csv")
    for split in ("validation", "test"):
        final_head = head[(head.boundary == 7) & (head.split == split)]
        assert set(final_head.arm) <= arms and sorted(final_head.task.unique()) == list(range(8))
        assert final_head[["mean_head_row_norm", "mean_head_bias", "own_max_logit",
                           "rival_max_logit"]].notna().all().all()
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## Head at the final task" in text and "# Split: validation" in text and "# Split: test" in text
    confusion = pd.read_csv(out / "task_confusion.csv")
    counts = confusion[(confusion.task == 7) & (confusion.split == "test")].groupby("arm")["count"].sum()
    assert (counts == int(test[test.task == 7].samples.iloc[0])).all()
    geometry_rows = pd.read_csv(out / "task_vector_geometry.csv") if geometry else None
    if geometry:
        assert {"relative_norm", "cosine"} <= set(geometry_rows.metric)
    else:
        assert (out / "task_vector_geometry.csv").read_text().strip() == ""
    with pytest.raises(FileExistsError):
        diagnose_run.main([str(root), "--device", "cpu"])


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
@pytest.mark.parametrize(("variant", "method"),
                         [(v, m) for v in ("ddinet_multiclass_cil", "tddi_paper_member", "mfp_siamese_member")
                          for m in ("task_arithmetic", "ties", "opcm", "magmax")]
                         + [("ddinet_multiclass_cil", m) for m in ("our", "opcm_task0", "magmax_task0")])
def test_merging_eight_tasks_three_members_and_review(data, monkeypatch, tiny, method, variant):
    paired = method == "our"
    if paired:
        method = "opcm"
    # "<method>_task0" runs a standalone member with args.merging_base="task0",
    # the way the diagnostic batch sets it (no CLI flag: train_cil.py is part
    # of the CL checkpoint contract hash and stays untouched).
    cli_task0 = method.endswith("_task0")
    method = method.removesuffix("_task0")
    task0_base = paired or cli_task0
    ddinet = variant == "ddinet_multiclass_cil"
    mfp = variant == "mfp_siamese_member"
    cache_root = data["root"] / "fingerprints"
    records = {"B": "CCO"}
    for split, count in (("train", 534), ("validation", 534), ("test", 178)):
        records.update({f"{split}_{index}": "CC" for index in range(count)})
    fingerprint_config = MorganFingerprintConfig(n_bits=2048, consumer="mfp_siamese") if mfp else None
    build_ddinet_fingerprint_cache(cache_root, records, **({"config": fingerprint_config} if mfp else {}))
    monkeypatch.setattr(merging, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])

    def expand(previous, previous_map, class_map, **kwargs):
        if mfp:
            assert kwargs["input_dim"] == 4096
            return MFPSiameseMember(MFPSiameseMemberConfig(
                encoder_hidden_dim=8, drug_latent_dim=4, classifier_hidden_dim=8, dropout=0.0,
                singleton_batchnorm_policy=MFP_SIAMESE_SINGLETON_BN_POLICY,
            ))
        if not ddinet:
            assert kwargs["input_dim"] == 2
            assert kwargs["method"] is None
            return TDDIPaperMember(TDDIPaperMemberConfig(
                input_dim=2, hidden_dims=(8, 4), num_classes=178, dropout=0.0,
            ))
        assert kwargs["input_dim"] == 2048
        assert kwargs["method"] == method
        return DDINetMember(DDINetMemberConfig(
            num_classes=178, hidden_dims=(8, 8, 4, 4), dropout=0.0,
            singleton_batchnorm_policy=DDINET_SINGLETON_BN_POLICY,
        ))

    monkeypatch.setattr(engine, "expand_model_for_seen_classes", expand)
    original_train = merging._train_expert
    expert_inputs = []
    events = []
    original_log = merging._log
    original_load = merging._load_task_arrays

    def load(args, **kwargs):
        if mfp and method in {"opcm", "magmax"} and kwargs["role"] == "train":
            task_id = args._merging_task_id
            if task_id > 0:
                assert events[-1] == ("merge", task_id - 1)
        return original_load(args, **kwargs)

    def log(message):
        if message.startswith("merge_complete boundary="):
            events.append(("merge", int(message.split("boundary=")[1].split()[0])))
        original_log(message)

    def train(*args, **kwargs):
        initial = kwargs["initial_state"]
        events.append(("train", kwargs["task_id"]))
        expert_inputs.append((kwargs["task_id"], None if initial is None else fold_state_digest(initial)))
        return original_train(*args, **kwargs)

    monkeypatch.setattr(merging, "_train_expert", train)
    monkeypatch.setattr(merging, "_log", log)
    monkeypatch.setattr(merging, "_load_task_arrays", load)
    root = data["root"] / method
    policy = "raw_identity" if ddinet or mfp else "task0_standard_frozen"
    for member in (0, 1, 2):
        prep = prepare_fold_preprocessing(
            data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
            member_id=member, validation_fold=member, policy=policy,
        )
        prep_path = save_fold_preprocessing(prep, data["root"] / f"prep_{member}")
        command = cli(data, extra=[
            "--method", method, "--variant", variant,
            "--norm", "none" if ddinet or mfp else "layernorm", "--activation", "relu", "--dropout", "0.3",
            "--preprocessing-policy", policy,
            "--ddinet-fingerprint-cache", str(cache_root), "--member-id", str(member),
            "--mfp-fingerprint-cache", str(cache_root),
            "--fold-preprocessing", str(prep_path), "--epochs", "1", "--batch-size", "79",
            "--outdir", str(root / f"member_{member}"), "--stop-after-task", "7",
        ])
        args = engine.parse_args(command[1:])
        if cli_task0:
            args.merging_base = "task0"
        if paired:
            our_comparison.main(["member", *command[1:]])
        else:
            merging.run_model_merging_member(args, engine=engine)
        member_root = root / f"member_{member}"
        if paired:
            member_root = root / "opcm" / f"member_{member}"
        base = torch.load(member_root / "experts/task_0.pt", weights_only=True)["model_state"]
        calls = expert_inputs[member * 8:(member + 1) * 8]
        if method == "opcm" and task0_base:
            # Task-0 base: expert 0 starts from the initialization, experts
            # 1..7 all fine-tune from the saved task-0 expert.
            assert calls[0][1] is not None and calls[0][1] != fold_state_digest(base)
            assert all(digest == fold_state_digest(base) for _, digest in calls[1:])
        elif method == "opcm":
            assert calls[0][1] is not None
            assert all(digest == calls[0][1] for _, digest in calls)
        elif method == "magmax":
            assert calls[0][1] is not None
            for task, digest in calls[1:]:
                previous = torch.load(member_root / f"experts/task_{task - 1}.pt", weights_only=True)["model_state"]
                assert digest == fold_state_digest(previous)
            merged0 = torch.load(member_root / "merged/task_0/model.pt", weights_only=True)["model_state"]
            # Task-0 base: boundary 0 is the task-0 expert itself.  Paper
            # MagMax instead adds half of task 0's vector to the initialization.
            assert (fold_state_digest(merged0) == fold_state_digest(base)) == task0_base
        else:
            assert calls[0] == (0, None)
            assert all(digest == fold_state_digest(base) for _, digest in calls[1:])
        if method in {"opcm", "magmax"}:
            assert events[member * 16:(member + 1) * 16] == [
                (phase, task) for task in range(8) for phase in ("train", "merge")
            ]
        for task in range(8):
            audit = json.loads((member_root / f"merged/task_{task}/merge_audit.json").read_text())
            assert audit["future_experts_used"] is False
            if ddinet or mfp:
                assert audit["model"]["singleton_batchnorm_policy"] == DDINET_SINGLETON_BN_POLICY
            else:
                assert "model" not in audit
            if method == "opcm" and task == 0:
                assert audit["batchnorm_policy"] == "expert_task0_state"
            else:
                assert audit["batchnorm_uses_stored_samples"] is False
            if task0_base:
                assert audit["pretrained_reference"] == "task0_expert"
                if task and method == "opcm":
                    assert set(audit["task_vector_norms_by_task"]) == {str(t) for t in range(1, task + 1)}
                if task and method == "magmax":
                    assert set(audit["selection"]["selected_parameter_counts_by_task"]) == {
                        str(t) for t in range(1, task + 1)}
            else:
                assert "pretrained_reference" not in audit
        config = json.loads((member_root / "run_config.json").read_text())
        assert config.get("merging_base") == ("task0" if task0_base else None)
        if ddinet or mfp:
            assert config["arguments"].get("merging_base") == ("task0" if cli_task0 else None)
        if ddinet:
            assert config["model"]["hidden_dims"] == [1024, 512, 256, 128]
            assert config["ddinet_fingerprint_manifest_sha256"]
        elif mfp:
            assert config["model"]["shared_encoder"]["dimensions"] == [2048, 512, 256]
            assert config["mfp_fingerprint_manifest_sha256"]
        else:
            assert "ddinet_fingerprint_manifest_sha256" not in config

    if cli_task0:
        rejected = engine.parse_args([*command[1:], "--method", "task_arithmetic"])
        rejected.outdir = root / "rejected"
        rejected.merging_base = "task0"
        with pytest.raises(ValueError, match="only applies to OPCM and MagMax"):
            merging.run_model_merging_member(rejected, engine=engine)
        assert not rejected.outdir.exists()

    if paired:
        import pandas as pd
        from src.data.stratified_folds import fold_file_sha256
        our_comparison.main(["package", str(root)])
        table = pd.read_csv(root / "macro_f1_comparison.csv")
        assert len(table) == 24 and table.loc[table.task == 0, "macro_f1"].nunique() == 1
        assert table[table.task == 7].seen_classes.tolist() == [178] * 3
        for member in range(3):
            audit = json.loads((root / f"audit/member_{member}/task_7.json").read_text())
            reference = root / f"opcm/member_{member}/experts/{our_comparison.REFERENCE_FILE}"
            assert audit["reference_sha256"] == fold_file_sha256(reference)
            task0 = torch.load(root / f"opcm/member_{member}/experts/task_0.pt", weights_only=True)["model_state"]
            saved_reference = torch.load(reference, weights_only=True)["model_state"]
            assert fold_state_digest(saved_reference) == fold_state_digest(task0)
            for record in audit["shared_experts"]:
                assert record["sha256"] == fold_file_sha256(root / record["path"])
            assert audit["methods"]["our"]["projected_layers"]
            for arm in ("our", "average"):
                final = torch.load(root / f"{arm}/member_{member}/merged/task_7/model.pt", weights_only=True)
                assert len(final["active_rows"]) == 178 and final["method"] == arm
        _check_diagnostics(root, arms={"opcm", "average", "our"}, geometry=True)
        # Running the extra arms must not change the experts or OPCM baseline.
        import numpy as np
        standalone = root / "standalone_last_member"
        args.outdir = standalone
        merging.run_model_merging_member(args, engine=engine, merging_base=our_comparison.MERGING_BASE)
        for t in range(8):
            paired_member = root / "opcm/member_2"
            def state_digest(folder):
                saved = torch.load(folder / f"experts/task_{t}.pt", weights_only=True)
                return fold_state_digest(saved["model_state"])
            assert state_digest(standalone) == state_digest(paired_member)
            relative = f"merged/task_{t}/test_predictions.npz"
            with np.load(standalone / relative) as single, np.load(paired_member / relative) as comparison:
                np.testing.assert_array_equal(single["probabilities"], comparison["probabilities"])
        with ZipFile(root / f"{root.name}_metrics_review.zip") as review:
            assert all(name.endswith((".json", ".csv")) for name in review.namelist())
        return
    archive = build_ensemble(root, method=method)
    with ZipFile(archive) as zipped:
        names = zipped.namelist()
        assert not any(name.endswith((".npz", ".pt")) for name in names)
        assert all(f"member_{member}/run_config.json" in names for member in (0, 1, 2))
        assert "ensemble_summary.json" in names
    summary = json.loads((root / "ensemble_summary.json").read_text())
    assert summary["tasks"] == 8 and summary["members"] == [0, 1, 2]
    assert summary["sequential_merge"] == (method in {"opcm", "magmax"})
    if ddinet:
        assert summary["model"]["variant"] == "ddinet_multiclass_cil"
    if mfp:
        assert summary["model"]["variant"] == "mfp_siamese_member"
    assert 0 <= summary["final_macro_f1"] <= 1
    assert summary.get("merging_base") == ("task0" if cli_task0 else None)
    if cli_task0:
        assert summary["expert_generation"] == (
            "sequential_finetuning_from_task0_checkpoint" if method == "magmax"
            else "independent_from_task0_checkpoint")

    if not ddinet:
        return
    _check_diagnostics(root, arms={method}, geometry=method in {"task_arithmetic", "ties"} or cli_task0,
                       keep_logits=cli_task0, keep_features=cli_task0)
    config_path = root / "member_2/run_config.json"
    config["model"]["hidden_dims"][-1] = 256
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="configuration mismatch"):
        build_ensemble(root, method=method)
