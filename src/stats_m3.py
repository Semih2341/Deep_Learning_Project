"""Milestone 3: subject-level significance of the calibration results.

The ± in summary.md is the spread over seeds. Here the unit is the subject: for every
alignment reference and calibration size n, each subject's test accuracy is averaged over the
3 seeds and the 9 paired differences are tested with an exact two-sided Wilcoxon signed-rank
test. p-values are Holm-corrected over the n values of each comparison. With 9 subjects the
smallest possible p is 2/512 = 0.0039 (all subjects better in the same direction).

    python src/stats_m3.py   # -> results_m3/stats.{md,json}
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_m3 import load, selected_rows  # noqa: E402

COMPARISONS = [("finetune", "scratch"), ("finetune", "align")]
REF_TITLE = {"calib": "alignment from the calibration trials only (main)",
             "session": "alignment per session (M2 protocol)"}


def holm(p):
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def subject_means(df, method, ref, n):
    d = df[(df.method == method) & (df.ea_ref == ref)]
    if method == "align" and ref == "session":
        d = d[d.n == 0]  # session alignment does not depend on n
    else:
        d = d[d.n == n]
    return d.groupby("subject").test.mean()


def run(df):
    rows = []
    for ref in ("calib", "session"):
        for a, b in COMPARISONS:
            block = []
            for n in sorted(df[(df.method == a) & (df.n > 0)].n.unique()):
                diff = (subject_means(df, a, ref, n) - subject_means(df, b, ref, n)).dropna()
                if len(diff) != 9:
                    continue
                block.append({"ea_ref": ref, "comparison": f"{a} - {b}", "n": int(n),
                              "mean_diff": float(diff.mean()), "median_diff": float(diff.median()),
                              "better": int((diff > 0).sum()), "subjects": len(diff),
                              "p": float(wilcoxon(diff, alternative="two-sided").pvalue)})
            for r, p_adj in zip(block, holm(np.array([r["p"] for r in block]))):
                r["p_holm"] = float(p_adj)
            rows += block
    return rows


def to_markdown(rows):
    lines = ["# Milestone 3: subject-level Wilcoxon tests", "",
             "Unit = subject (test accuracy averaged over 3 seeds), 9 paired differences per row, "
             "exact two-sided Wilcoxon signed-rank test, Holm correction over n within each block. "
             "Smallest possible p with 9 subjects: 0.0039.", ""]
    for ref in ("calib", "session"):
        for comp in dict.fromkeys(r["comparison"] for r in rows):
            block = [r for r in rows if r["ea_ref"] == ref and r["comparison"] == comp]
            if not block:
                continue
            lines += [f"### {comp}, {REF_TITLE[ref]}", "",
                      "| n | mean Δ (pp) | median Δ (pp) | subjects better | p | p (Holm) |",
                      "|---|---|---|---|---|---|"]
            for r in block:
                lines.append(f"| {r['n']} | {r['mean_diff']:+.2f} | {r['median_diff']:+.2f} | "
                             f"{r['better']}/{r['subjects']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", default="results_m3")
    args = parser.parse_args()
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.results_dir)
    sel = json.loads((out / "selected.json").read_text())
    rows = run(selected_rows(load(out / "calib"), sel))
    (out / "stats.json").write_text(json.dumps(rows, indent=1))
    md = to_markdown(rows)
    (out / "stats.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
