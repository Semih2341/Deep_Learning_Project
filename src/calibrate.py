"""Milestone 3 - Contribute: how many calibration trials does a new user need?

For a target subject k we take n labeled calibration trials from session 0train (runs 0-4,
class-balanced, nested: the 16-trial set contains the 8-trial set, and so on) and compare:

* scratch  - ShallowFBCSPNet trained from random weights on the n trials only
* align    - the LOSO model pretrained on the other 8 subjects (improve.py --save-model), no
             training; the target data is only re-aligned (Euclidean alignment). Needs no labels.
* finetune - the same pretrained model, re-aligned and then fine-tuned on the n labeled trials

Where the Euclidean-alignment reference R of the target subject comes from (--ea-ref):

* calib   - R is computed from the n calibration trials only and applied to the calibration,
            validation and test data. Nothing from the test session is used (realistic setting).
            With n = 0 there is nothing to align with, so the data is left unaligned.
* session - as in Milestone 2: each session is aligned with its own R, computed from all its
            unlabeled trials (the test session uses its unlabeled test trials).

Every training run has the same budget (--steps optimizer steps, AdamW, cosine decay, batch
min(64, n windows)). The validation set is run 5 of the target's 0train session (48 trials). It is
used to tune the learning rate / fine-tuning scope (see run_m3.sh), and it gives the secondary,
valid-selected result. The primary result is the model after the fixed budget. The test session
is evaluated only at the end and never used for any decision.

Usage:
    python src/calibrate.py --method finetune --scope full --lr 1e-4 --ea-ref calib --seed 1
    python src/calibrate.py --method scratch --lr 6.25e-4 --ea-ref session --seed 1
    python src/calibrate.py --method align --ea-ref calib --seed 1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from improve import (ALL_SUBJECTS, N_CLASSES, WINDOWS_PER_TRIAL, build_model,  # noqa: E402
                     ea_matrix, environment_info, evaluate, load_subject, set_seed)

DEFAULT_N = [0, 8, 16, 32, 64, 128, 240]


# ---------------------------------------------------------------- data
def calibration_trials(y_windows, n, seed, subject):
    """Indices of n class-balanced trials; nested over n for a fixed (seed, subject)."""
    y_trial = y_windows.reshape(-1, WINDOWS_PER_TRIAL)[:, 0]
    rng = np.random.RandomState(seed * 100 + subject)
    per_class = [rng.permutation(np.flatnonzero(y_trial == c)) for c in range(N_CLASSES)]
    if n >= len(y_trial):
        return np.arange(len(y_trial))
    return np.sort(np.concatenate([p[:n // N_CLASSES] for p in per_class]))


def trial_windows(trials):
    return (trials[:, None] * WINDOWS_PER_TRIAL + np.arange(WINDOWS_PER_TRIAL)).ravel()


def align(W, X):
    return np.einsum("cd,ndt->nct", W, X).astype(np.float32)


def prepare(data, n, ea_ref, seed, subject):
    """Calibration / valid / test arrays of one target subject for n calibration trials."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["valid"], data["test"]
    idx = trial_windows(calibration_trials(ytr, n, seed, subject)) if n else np.array([], int)
    Xc, yc = Xtr[idx], ytr[idx]
    if ea_ref == "session":
        W0 = ea_matrix(np.concatenate([Xtr, Xva]))  # whole 0train session, unlabeled
        W1 = ea_matrix(Xte)                           # whole 1test session, unlabeled
        Xc, Xva, Xte = align(W0, Xc) if n else Xc, align(W0, Xva), align(W1, Xte)
    elif n:  # calib: one reference from the n calibration trials, for all data
        W = ea_matrix(Xc)
        Xc, Xva, Xte = align(W, Xc), align(W, Xva), align(W, Xte)
    return (Xc, yc), (Xva, yva), (Xte, yte)


# ---------------------------------------------------------------- one run
def train(model, Xc, yc, Xva, yva, args, scope):
    params = ([p for n_, p in model.named_parameters() if n_.startswith("final_layer")]
              if scope == "head" else list(model.parameters()))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    bs = min(args.batch_size, len(Xc))
    best = {"acc": -1.0, "loss": np.inf, "step": 0, "state": None}
    curve, perm, pos = [], torch.randperm(len(Xc), device=Xc.device), 0
    for step in range(1, args.steps + 1):
        # head-only: BatchNorm statistics and dropout of the pretrained body stay frozen
        model.train(scope != "head")
        if pos + bs > len(Xc):
            perm, pos = torch.randperm(len(Xc), device=Xc.device), 0
        b = perm[pos:pos + bs]
        pos += bs
        opt.zero_grad()
        nn.functional.cross_entropy(model(Xc[b]), yc[b]).backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0:
            va_loss, va_acc, _, _ = evaluate(model, Xva, yva)
            curve.append({"step": step, "valid_acc": va_acc, "valid_loss": va_loss})
            if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
                best = {"acc": va_acc, "loss": va_loss, "step": step,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    return best, curve


def run_subject(args, subject, device):
    data = load_subject(args.data_npz, subject)
    to_t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    out = []
    for n in args.n_trials:
        if n == 0 and args.method != "align":
            continue
        if args.method == "align" and args.ea_ref == "session" and n > 0:
            continue  # session alignment does not depend on n: identical to n = 0
        set_seed(args.seed)
        (Xc, yc), (Xva, yva), (Xte, yte) = prepare(data, n, args.ea_ref, args.seed, subject)
        Xc, Xva, Xte = to_t(Xc), to_t(Xva), to_t(Xte)
        yc, yva, yte = to_t(yc, torch.long), to_t(yva, torch.long), to_t(yte, torch.long)
        model = build_model("shallow", Xva.shape[1], Xva.shape[2]).to(device)
        if args.method in ("align", "finetune"):
            f = Path(args.pretrained) / f"loso_shallow_ea_seed{args.seed}" / f"subject_{subject:02d}.pt"
            model.load_state_dict(torch.load(f, map_location=device))
        t0 = time.time()
        r = {"n_trials": n}
        if args.method == "align":
            _, va_acc, _, _ = evaluate(model, Xva, yva)
            _, te_acc, y_true, y_pred = evaluate(model, Xte, yte)
            r |= {"valid_acc": va_acc, "test_acc": te_acc, "valid_acc_best": va_acc,
                  "test_acc_best": te_acc, "best_step": 0, "curve": []}
        else:
            best, curve = train(model, Xc, yc, Xva, yva, args, args.scope)
            _, va_acc, _, _ = evaluate(model, Xva, yva)
            _, tr_acc, _, _ = evaluate(model, Xc, yc)
            _, te_acc, y_true, y_pred = evaluate(model, Xte, yte)  # primary: after the full budget
            model.load_state_dict(best["state"])
            _, te_best, _, y_pred_best = evaluate(model, Xte, yte)  # secondary: valid-selected
            r |= {"valid_acc": va_acc, "train_acc": tr_acc, "test_acc": te_acc,
                  "valid_acc_best": best["acc"], "test_acc_best": te_best,
                  "best_step": best["step"], "y_pred_best": y_pred_best, "curve": curve}
        r |= {"y_true": y_true, "y_pred": y_pred, "time_s": time.time() - t0}
        out.append(r)
        print(f"{run_name(args)} subject {subject} n={n}: test {100 * r['test_acc']:.2f}% "
              f"(valid {100 * r['valid_acc']:.2f}%, valid-selected test "
              f"{100 * r['test_acc_best']:.2f}%)", flush=True)
    return out


def run_name(args):
    name = f"{args.method}_{args.ea_ref}"
    if args.method == "finetune":
        name += f"_{args.scope}"
    if args.method != "align":
        name += f"_lr{args.lr:g}"
    return name + f"_seed{args.seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", choices=["scratch", "align", "finetune"], required=True)
    parser.add_argument("--ea-ref", choices=["calib", "session"], default="calib")
    parser.add_argument("--scope", choices=["full", "head"], default="full",
                        help="finetune: all layers, or only the classifier layer")
    parser.add_argument("--lr", type=float, default=6.25e-4)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-trials", default=",".join(map(str, DEFAULT_N)))
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--seed", type=int, default=20200220)
    parser.add_argument("--data-npz", default="../data_npz")
    parser.add_argument("--pretrained", default="../models_m3")
    parser.add_argument("--out-dir", default="results_m3/calib")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.n_trials = [int(n) for n in args.n_trials.split(",")]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    subjects = ALL_SUBJECTS if args.subjects == "all" else [int(s) for s in args.subjects.split(",")]
    out_dir = Path(args.out_dir) / run_name(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in subjects:
        out_file = out_dir / f"subject_{s:02d}.json"
        if out_file.exists() and not args.overwrite:
            print(f"skip {out_file}")
            continue
        res = run_subject(args, s, device)
        cfg = {k: getattr(args, k) for k in ("method", "ea_ref", "scope", "lr", "steps",
                                             "eval_every", "batch_size", "seed")}
        out_file.write_text(json.dumps({**cfg, "test_subject": s, "results": res,
                                        "env": environment_info(device)}))


if __name__ == "__main__":
    main()
