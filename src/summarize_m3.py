"""Milestone 3 results: setting selection on validation and the calibration tables.

    python src/summarize_m3.py --select   # tuning runs (seed 20200220) -> results_m3/selected.json
    python src/summarize_m3.py            # results_m3/summary.{md,csv} for the selected settings

Selection uses only validation accuracy (run 5 of the target subject), averaged over the 9
subjects and all calibration sizes. Test accuracy is never looked at for any choice.
Values in the tables: the mean over the 9 subjects is computed per seed, then mean ± std over
the 3 seeds.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

TUNE_SEED = 20200220


def load(calib_dir):
    rows = []
    for f in sorted(Path(calib_dir).glob("*_seed*/subject_*.json")):
        r = json.loads(f.read_text())
        for x in r["results"]:
            rows.append({"method": r["method"], "ea_ref": r["ea_ref"],
                         "scope": r["scope"] if r["method"] == "finetune" else "",
                         "lr": r["lr"] if r["method"] != "align" else 0.0,
                         "seed": r["seed"], "subject": r["test_subject"], "n": x["n_trials"],
                         "valid": 100 * x["valid_acc"], "test": 100 * x["test_acc"],
                         "valid_best": 100 * x["valid_acc_best"],
                         "test_best": 100 * x["test_acc_best"]})
    return pd.DataFrame(rows)


def config_args(scope, lr):
    return (f"--scope {scope} " if scope else "") + f"--lr {lr:g}"


def select(df, out_dir):
    t = df[(df.seed == TUNE_SEED) & (df.ea_ref == "calib") & df.method.isin(["scratch", "finetune"])]
    complete = t.groupby(["method", "scope", "lr"]).filter(lambda g: g.subject.nunique() == 9)
    tab = (complete.groupby(["method", "scope", "lr"]).valid.mean().rename("mean valid acc (%)")
           .reset_index().sort_values(["method", "mean valid acc (%)"], ascending=[True, False]))
    chosen = {}
    for method, g in tab.groupby("method"):
        best = g.iloc[0]
        chosen[method] = {"scope": best.scope, "lr": best.lr, "valid": round(best["mean valid acc (%)"], 2),
                          "args": config_args(best.scope, best.lr)}
    tab["mean valid acc (%)"] = tab["mean valid acc (%)"].round(2)
    chosen["tuning"] = tab.to_dict("records")
    (Path(out_dir) / "selected.json").write_text(json.dumps(chosen, indent=1))
    print("Tuning on validation (seed 20200220, calib alignment, mean over subjects and n):")
    print(tab.to_string(index=False))
    print("selected:", {m: chosen[m]["args"] for m in ("scratch", "finetune")})


def selected_rows(df, sel):
    keep = (df.method == "align")
    for m in ("scratch", "finetune"):
        keep |= (df.method == m) & (df.scope == sel[m]["scope"]) & (df.lr == sel[m]["lr"])
    return df[keep]


def table(df, metric="test"):
    """Rows n, columns method x ea_ref; mean ± std over seeds of the 9-subject mean."""
    per_seed = (df.groupby(["ea_ref", "method", "n", "seed"])
                .filter(lambda g: g.subject.nunique() == 9)
                .groupby(["ea_ref", "method", "n", "seed"])[metric].mean())
    agg = per_seed.groupby(["ea_ref", "method", "n"]).agg(["mean", "std", "count"])
    return agg


def fmt(m, s):
    return "–" if pd.isna(m) else (f"{m:.2f}" if pd.isna(s) else f"{m:.2f} ± {s:.2f}")


def to_markdown(df, sel):
    agg = table(df, "test")
    agg_b = table(df, "test_best")
    agg_v = table(df, "valid")
    ns = sorted(df.n.unique())
    lines = []
    for ref, title in [("calib", "Alignment from the calibration trials only (realistic, main)"),
                       ("session", "Alignment per session, test session from its unlabeled trials (as in M2)")]:
        lines += [f"### {title}", "",
                  "| Calibration trials n | Scratch (baseline) | Align only (no labels) | Fine-tune | Δ fine-tune − scratch (pp) | Fine-tune, valid-selected | Fine-tune valid acc |",
                  "|---|---|---|---|---|---|---|"]
        for n in ns:
            g = lambda m, a=agg: a.loc[(ref, m, n)] if (ref, m, n) in a.index else pd.Series({"mean": float("nan"), "std": float("nan")})
            # session alignment does not use the calibration trials: align-only is the n = 0 value
            al = g("align") if ref == "calib" else agg.loc[(ref, "align", 0)] \
                if (ref, "align", 0) in agg.index else g("align")
            sc, ft = g("scratch"), g("finetune")
            d = paired_delta(df, ref, n)
            lines.append(f"| {n} | {fmt(sc['mean'], sc['std'])} | {fmt(al['mean'], al['std'])} "
                         f"| **{fmt(ft['mean'], ft['std'])}** | {d} "
                         f"| {fmt(*g('finetune', agg_b)[['mean', 'std']])} | {fmt(*g('finetune', agg_v)[['mean', 'std']])} |")
        lines.append("")
    lines += [f"Selected on validation: scratch `{sel['scratch']['args']}`, fine-tune `{sel['finetune']['args']}`.", ""]
    # per subject, realistic alignment
    lines += ["### Per subject (calib alignment, test acc %, mean over seeds)", "",
              "| Method | n | " + " | ".join(str(s) for s in range(1, 10)) + " | improved vs. scratch |",
              "|---|---|" + "---|" * 10]
    ps = df[df.ea_ref == "calib"].groupby(["method", "n", "subject"]).test.mean()
    for n in [8, 32, 240]:
        for m in ("scratch", "align", "finetune"):
            if (m, n) not in ps.index.droplevel(2):
                continue
            v = ps.loc[(m, n)]
            imp = ""
            if m != "scratch" and ("scratch", n) in ps.index.droplevel(2):
                imp = f"{int((v > ps.loc[('scratch', n)]).sum())}/9"
            lines.append(f"| {m} | {n} | " + " | ".join(f"{v.get(s, float('nan')):.1f}" for s in range(1, 10)) + f" | {imp} |")
    return "\n".join(lines) + "\n"


def paired_delta(df, ref, n):
    d = df[(df.ea_ref == ref) & (df.n == n)]
    p = d.pivot_table(index=["seed", "subject"], columns="method", values="test")
    if not {"scratch", "finetune"} <= set(p.columns):
        return "–"
    per_seed = (p.finetune - p.scratch).groupby("seed").mean()
    return fmt(per_seed.mean(), per_seed.std())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_m3")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    df = load(Path(args.results_dir) / "calib")
    if df.empty:
        print("No result files found.")
        return
    if args.select:
        select(df, args.results_dir)
        return
    sel = json.loads((Path(args.results_dir) / "selected.json").read_text())
    df = selected_rows(df, sel)
    df.to_csv(Path(args.results_dir) / "summary.csv", index=False, float_format="%.2f")
    md = to_markdown(df, sel)
    (Path(args.results_dir) / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
