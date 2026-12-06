"""Milestone 3, second question: which channels and frequency bands does the model use?

Occlusion analysis of the 27 pretrained LOSO models (ShallowFBCSPNet + Euclidean alignment,
9 folds x 3 seeds). Each model is evaluated on the test session of its held-out subject:

* channels - one channel at a time is set to zero after the alignment. The alignment
             X <- R^-1/2 X is a symmetric (ZCA) whitening, which keeps each aligned channel as
             close as possible to its own electrode. (Zeroing an electrode *before* the alignment
             is not usable: R^-1/2 mixes all channels, and every model then drops to chance.)
* bands    - one frequency band at a time is removed with a band-stop filter
             (4th-order Butterworth, zero phase).

The drop in accuracy (and in per-class recall) against the intact data shows how much the model
relies on that electrode or band. The models are not retrained; no decision uses the test data.

    python src/analyze_m3.py --data-npz ../data_npz --pretrained ../models_m3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from improve import ALL_SUBJECTS, N_CLASSES, SFREQ, build_model, ea_matrix, evaluate, load_subject  # noqa: E402

CHANNELS = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]  # BNCI2014_001 order
BANDS = {"theta 4-8": (4, 8), "mu/alpha 8-13": (8, 13), "low beta 13-20": (13, 20),
         "high beta 20-30": (20, 30), "gamma 30-38": (30, 38)}
CLASSES = ["feet", "left hand", "right hand", "tongue"]
SEEDS = [20200220, 1, 2]


def scores(model, X, y, device):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    _, acc, y_true, y_pred = evaluate(model, Xt, yt)
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    recall = [float((y_pred[y_true == c] == c).mean()) for c in range(N_CLASSES)]
    return 100 * acc, [100 * r for r in recall]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-npz", default="../data_npz")
    parser.add_argument("--pretrained", default="../models_m3")
    parser.add_argument("--out", default="results_m3/analysis/occlusion.json")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = []
    for subject in ALL_SUBJECTS:
        X, y = load_subject(args.data_npz, subject)["test"]
        W = ea_matrix(X)  # session alignment, as in M2 / the pretraining
        al = lambda Z: np.einsum("cd,ndt->nct", W, Z).astype(np.float32)
        Xa = al(X)
        for seed in SEEDS:
            model = build_model("shallow", X.shape[1], X.shape[2]).to(device)
            f = Path(args.pretrained) / f"loso_shallow_ea_seed{seed}" / f"subject_{subject:02d}.pt"
            model.load_state_dict(torch.load(f, map_location=device))
            acc, rec = scores(model, Xa, y, device)
            rows.append({"subject": subject, "seed": seed, "kind": "intact", "name": "-",
                         "acc": acc, "recall": rec})
            for c, ch in enumerate(CHANNELS):
                Xo = Xa.copy()
                Xo[:, c] = 0.0
                a, r = scores(model, Xo, y, device)
                rows.append({"subject": subject, "seed": seed, "kind": "channel", "name": ch,
                             "acc": a, "recall": r})
            for name, (lo, hi) in BANDS.items():
                sos = butter(4, [lo, hi], btype="bandstop", fs=SFREQ, output="sos")
                a, r = scores(model, sosfiltfilt(sos, Xa, axis=-1).astype(np.float32), y, device)
                rows.append({"subject": subject, "seed": seed, "kind": "band", "name": name,
                             "acc": a, "recall": r})
        print(f"subject {subject} done", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"channels": CHANNELS, "bands": list(BANDS),
                                          "classes": CLASSES, "rows": rows}))
    summarize(rows)


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    base = df[df.kind == "intact"].set_index(["subject", "seed"]).acc
    df["drop"] = df.apply(lambda r: base[(r.subject, r.seed)] - r.acc, axis=1)
    for kind in ("band", "channel"):
        d = (df[df.kind == kind].groupby(["name", "seed"])["drop"].mean()
             .groupby("name").agg(["mean", "std"]).sort_values("mean", ascending=False))
        print(f"\naccuracy drop (pp) when removing one {kind}, mean over subjects, mean ± std over seeds")
        print(d.round(2).head(10).to_string())


if __name__ == "__main__":
    main()
