"""Run three causal merge trajectories on one set of DDINet OPCM experts per fold.

All three arms use the task-0 base: the task-0 expert is the reference W0,
experts 1..7 fine-tune independently from it, and OPCM runs as the
``merging_base="task0"`` variant of ``run_model_merging_member``.
"""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.data.stratified_folds import fold_file_sha256
from src.methods import our
from src.methods.our import RANK, RETREAT, STEP, merge_backbone
from src.training import model_merging_training as training
from src.training import train_cil as engine


METHODS = ("opcm", "average", "our")
MERGING_BASE = "task0"
REFERENCE_FILE = "task0_base_reference.pt"


def prediction_path(root, method, member, task):
    return root / method / f"member_{member}/merged/task_{task}/test_predictions.npz"


def group_scores(labels, predictions, classes, new):
    scores = f1_score(labels, predictions, labels=classes, average=None, zero_division=0)
    mask = np.isin(classes, new)
    return {"macro_f1": float(scores.mean()), "new_macro_f1": float(scores[mask].mean()),
            "old_macro_f1": float(scores[~mask].mean()) if (~mask).any() else None}


class PairedComparison:
    def __init__(self, root, member):
        self.root = root
        self.member = member
        self.previous = {}
        self.validation = []
        self.checkpoints = []
        self.previous_val_f1 = {}

    def record_expert(self, path, validation, epochs):
        self.validation.append(validation)
        self.checkpoints.append({"task": len(self.checkpoints), "path": path.relative_to(self.root).as_posix(),
                                 "sha256": fold_file_sha256(path),
                                 "expert_new_mask_val_macro_f1": max(row["val_macro_f1"] for row in epochs)})

    def evaluate_boundary(self, *, boundary, model, reference, expert, opcm, keys, global_map, rows_by_task,
                          device, batch_size, test_values, test_labels, sample_ids):
        seen = sorted(row for t in range(boundary + 1) for row in rows_by_task[t])
        inverse = {row: cls for cls, row in global_map.items()}
        new_rows = sorted(rows_by_task[boundary])
        classes = [inverse[row] for row in seen]
        new_classes = [inverse[row] for row in new_rows]
        if boundary == 0:
            init_path = self.root / f"opcm/member_{self.member}/experts/{REFERENCE_FILE}"
            torch.save({"model_state": reference}, init_path)
            self.reference_sha256 = fold_file_sha256(init_path)

        def evaluate(values, labels, rows):
            return training._evaluate(engine, model, values, labels, global_map=global_map,
                                      active_rows=rows, device=device, batch_size=batch_size)

        diagnostics = {}
        for method in METHODS:
            layers = {}
            if method == "opcm" or boundary == 0:
                state = opcm
            else:
                state, layers = merge_backbone(reference, self.previous[method], expert, opcm,
                                               keys, project=method == "our")
            if method != "opcm":
                self.previous[method] = state
            model.load_state_dict(state)
            predictions = []
            for values, labels in self.validation:
                _, outputs = evaluate(values, labels, seen)
                predictions.append(outputs.predictions)
            val_labels = np.concatenate([labels for _, labels in self.validation])
            val_pred = np.concatenate(predictions)
            scores = group_scores(val_labels, val_pred, classes, new_classes)
            if boundary:
                old = ~np.isin(val_labels, new_classes)
                old_classes = [cls for cls in classes if cls not in new_classes]
                scores["before_merge_on_old"] = self.previous_val_f1[method]
                scores["after_merge_on_old"] = float(f1_score(val_labels[old], val_pred[old], labels=old_classes,
                                                               average="macro", zero_division=0))
            self.previous_val_f1[method] = scores["macro_f1"]
            metric, _ = evaluate(*self.validation[-1], new_rows)
            scores["merged_new_mask_val_macro_f1"] = metric["macro_f1"]
            scores["merged_seen_mask_on_new_val_macro_f1"] = float(f1_score(
                self.validation[-1][1], predictions[-1], labels=new_classes, average="macro", zero_division=0,
            ))
            diagnostics[method] = {"validation": scores, "projected_layers": layers}
            if method != "opcm":
                _, outputs = evaluate(test_values, test_labels, seen)
                path = prediction_path(self.root, method, self.member, boundary)
                path.parent.mkdir(parents=True, exist_ok=True)
                if boundary == 7:
                    torch.save({"model_state": state, "task_id": boundary, "method": method,
                                "active_rows": seen, "global_class_map": global_map}, path.parent / "model.pt")
                np.savez_compressed(path, sample_id=sample_ids, labels=outputs.labels,
                                    class_ids=outputs.class_ids, probabilities=outputs.probabilities)
            print(f"[PAIRED] member={self.member} task={boundary} method={method} val_macro_f1={scores['macro_f1']:.6f}",
                  flush=True)
        audit = {"member": self.member, "task": boundary, "new_classes": new_classes,
                 "reference_sha256": self.reference_sha256,
                 "method_sha256": fold_file_sha256(Path(our.__file__)),
                 "shared_experts": list(self.checkpoints), "methods": diagnostics}
        training._dump_json(self.root / "audit" / f"member_{self.member}/task_{boundary}.json", audit)


def package(root):
    rows, review = [], []
    configs = [json.loads((root / f"opcm/member_{m}/run_config.json").read_text()) for m in range(3)]
    for m, config in enumerate(configs):
        if (config["member_id"] != m or config["method"] != "opcm" or config.get("merging_base") != MERGING_BASE
                or config["protocol"] != "head_to_tail"
                or config["experiment_seed"] != 0 or config["fold_seed"] != 42
                or config["model"]["variant"] != "ddinet_multiclass_cil"):
            raise ValueError(f"Unexpected comparison source in member {m}")
        for key in ("model", "recipe", "implementation_sha256", "task_file_sha256", "ddinet_fingerprint_manifest_sha256"):
            if config[key] != configs[0][key]:
                raise ValueError(f"Comparison members disagree on {key}")
    for task in range(8):
        audits = []
        for m in range(3):
            path = root / "audit" / f"member_{m}/task_{task}.json"
            audit = json.loads(path.read_text())
            if (audit["member"] != m or audit["task"] != task or
                    [e["task"] for e in audit["shared_experts"]] != list(range(task + 1))):
                raise ValueError(f"Wrong expert trajectory: {path}")
            audits.append(audit)
            review.append(path)
        new = audits[0]["new_classes"]
        if any(a["new_classes"] != new for a in audits):
            raise ValueError("Members disagree on arriving classes")
        expected = None
        for method in METHODS:
            total = None
            for m in range(3):
                with np.load(prediction_path(root, method, m, task), allow_pickle=False) as artifact:
                    alignment = [artifact[key] for key in ("sample_id", "labels", "class_ids")]
                    if expected is None:
                        expected = alignment
                    if not all(np.array_equal(a, b) for a, b in zip(expected, alignment)):
                        raise ValueError(f"Prediction alignment mismatch: {method}/member_{m}/task_{task}")
                    p = artifact["probabilities"]
                    if p.shape != (len(expected[1]), len(expected[2])) or not np.isfinite(p).all():
                        raise ValueError("Invalid test probabilities")
                    if total is None:
                        total = p.astype(np.float64)
                    else:
                        total += p
            _, labels, classes = expected
            scores = group_scores(labels, classes[total.argmax(axis=1)], classes, new)
            rows.append({"task": task, "method": method, "test_samples": len(labels), "seen_classes": len(classes),
                         **scores})
    frame = pd.DataFrame(rows)
    table = root / "macro_f1_comparison.csv"
    frame.to_csv(table, index=False)
    final = frame[frame.task == 7].set_index("method").macro_f1.to_dict()
    summary = root / "comparison_summary.json"
    training._dump_json(summary, {"protocol": "head_to_tail", "backbone": "ddinet", "seed": 0, "fold_seed": 42,
                                  "merging_base": MERGING_BASE,
                                  "rank": RANK, "retreat": RETREAT, "step": STEP, "final_ensemble_macro_f1": final,
                                  "our_minus_opcm": final["our"] - final["opcm"],
                                  "our_minus_average": final["our"] - final["average"]})
    archive = root / f"{root.name}_metrics_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in [table, summary, *review, *(root / f"opcm/member_{m}/run_config.json" for m in range(3))]:
            zipped.write(path, path.relative_to(root))
    print(f"[FINAL] {final}\n[ZIP] {archive}", flush=True)


def main(argv):
    if argv[0] == "package":
        package(Path(argv[1]))
        return
    if argv[0] != "member":
        raise ValueError("Expected member or package")
    args = engine.parse_args(argv[1:])
    if (args.seed != 0 or args.fold_seed != 42 or args.stop_after_task != 7
            or engine.load_task_spec(args.task_file)["protocol"] != "head_to_tail"):
        raise ValueError("Expected a full seed-0 head-to-tail run with fold seed 42")
    root = Path(args.outdir).parent
    args.outdir = root / "opcm" / f"member_{args.member_id}"
    training.run_model_merging_member(args, engine=engine, paired_comparison=PairedComparison(root, args.member_id),
                                      merging_base=MERGING_BASE)


if __name__ == "__main__":
    main(sys.argv[1:])
