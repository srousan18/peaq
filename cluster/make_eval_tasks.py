"""Write cluster/tasks/e11.tsv: evaluate the rebuttal training runs (E11).

One task per model file found under runs/<group>/<id>/: every saved checkpoint
(model_<step>.zip) and, once the run has finished, the final model.zip. Each model is
evaluated on the 156 equivalent MQT Bench pairs (no Cluster); final models also on the
paper's 969 random pairs. Env settings (W, K, ablation masks, trace mode) come from the
run's logs/config.json. Results go to results/rebuttal/e11/<group>/<id>@<step>_<suite>.jsonl.

Rerun it later to pick up newly finished runs: task ids are stable, so the queue skips
everything already done. Submit with one CPU per task:
  python cluster/make_eval_tasks.py
  cluster/submit.sh e11 1 naples:8
"""
import glob
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    tasks = []
    for cfg_path in sorted(glob.glob(os.path.join(REPO, "runs", "*", "*", "logs", "config.json"))):
        run_dir = os.path.dirname(os.path.dirname(cfg_path))
        group, run_id = run_dir.split(os.sep)[-2:]
        if group == "smoke":
            continue
        with open(cfg_path) as f:
            finished = json.load(f).get("status") == "finished"
        models = sorted(glob.glob(os.path.join(run_dir, "model_*.zip")))
        if finished:
            models.append(os.path.join(run_dir, "model.zip"))
        for model in models:
            stem = os.path.basename(model)[:-len(".zip")]
            tag = "final" if stem == "model" else stem.split("_")[-1]
            rel = os.path.relpath(model, REPO)
            out = f"results/rebuttal/e11/{group}/{run_id}@{tag}"
            tasks.append((f"e11_{run_id}@{tag}_mqtbench",
                          f"python experiments/rebuttal_eval.py --suite mqtbench --reference equivalent "
                          f"--prep none --models {rel} --out {out}_mqtbench.jsonl"))
            if tag == "final":
                tasks.append((f"e11_{run_id}@{tag}_random",
                              f"python experiments/rebuttal_eval.py --suite random --prep none "
                              f"--models {rel} --out {out}_random.jsonl"))
    path = os.path.join(REPO, "cluster", "tasks", "e11.tsv")
    with open(path, "w") as f:
        for tid, cmd in tasks:
            f.write(f"{tid}\t{cmd}\n")
    print(f"{path}: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
