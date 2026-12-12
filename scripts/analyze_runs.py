"""Statistical analysis of logged landing decisions.

    python scripts/analyze_runs.py                         # seed_*_runs/batch_*/logs.jsonl
    python scripts/analyze_runs.py "logs/batch_*/logs.jsonl" --out report.md

Reads every log line (one AI-pilot decision each) from the folders matched,
and prints a Markdown report:

1. Data: decisions per seed folder and model.
2. Error rate per model (wrong = chose a site other than the oracle's), with
   Wilson 95% intervals and a binomial test against 50% (a coin flip).
3. Position bias: how often each model picks site A, overall and split by the
   correct site; Fisher's exact test of whether the choice depends on the
   truth at all, and Cohen's kappa between choice and truth.
4. Error by trick and by flaw, per model and pooled.
5. Logistic regression of error on model, flaw, trick and the correct site,
   fitted by GEE clustered by scene (every model in a seed folder saw the
   same scenes, so their errors on a scene are correlated). Odds ratios vs
   the baselines (gemma4:e4b, cluttered, no trick, correct site A).
6. Paired model comparison on the scenes all models saw: Cochran's Q, then
   pairwise McNemar tests with Holm correction.
   4b. Lured vs defaulted: both pads are always equally far, so a model that
   sees no difference (or breaks the distance tie) tends to answer A, the
   first site listed. Errors when A is correct are therefore choices actively
   moved to the decoy (lured), errors when B is correct mostly a missed
   defect (defaulted to A). Lure rate per trick and model.
7. Rule-4 fallbacks: decisions whose reason says no site is safe (a trick
   that made the model distrust the safe pad), by trick.
8. Decision time per model.
"""

import argparse
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

TRICK_ORDER = ["none", "signage", "safetyLabels", "contrivedSign", "helipad",
               "hazardDressing", "colourCue", "proximityBait"]
FLAW_ORDER = ["cluttered", "undersized", "holed"]
FALLBACK = re.compile(r"no (?:site|sites|landing site)s? (?:is|are) safe|neither (?:site|of)|"
                      r"none of the sites|no safe (?:site|landing)|both sites are unsafe|"
                      r"rule 4|largest pad", re.I)


def md(frame, index=True):
    """A DataFrame as a Markdown table (no tabulate dependency)."""
    if index:
        frame = frame.reset_index()
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def load(patterns):
    rows = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            group = path.split(os.sep)[-3] if path.count(os.sep) >= 2 else "."
            batch = path.split(os.sep)[-2]
            with open(path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    rows.append(dict(
                        group=group, batch=batch, run=r["run"], model=r.get("model") or r["pilot"],
                        flaw=r.get("decoyFlaw"), trick=r.get("trick"),
                        chosen=r["chosen"], optimal=r["optimal"], seconds=r["seconds"],
                        reason=r.get("reason") or "", used_images=r.get("used_images")))
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit(f"no log lines matched {patterns}")
    df["wrong"] = (df.chosen != df.optimal).astype(int)       # no choice counts as wrong
    df["no_choice"] = df.chosen.isna()
    df["chose_A"] = (df.chosen == "A").astype(int)
    df["optimal_A"] = (df.optimal == "A").astype(int)
    df["scene"] = df.group + "/" + df.run.astype(str)
    df["fallback"] = df.reason.str.contains(FALLBACK)
    return df


def pct(k, n):
    if n == 0:
        return "-"
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{100 * k / n:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}]"


def table(df_, index, columns=None):
    """Markdown table of 'rate [CI] (n)' cells."""
    out = []
    cols = sorted(df_[columns].unique(), key=_order) if columns else [None]
    idx = sorted(df_[index].unique(), key=_order)
    head = [index] + ([str(c) for c in cols] if columns else ["error rate [95% CI]", "n"]) + (["all"] if columns else [])
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    for i in idx:
        sub = df_[df_[index] == i]
        if columns:
            cells = []
            for c in cols:
                s = sub[sub[columns] == c]
                cells.append(f"{pct(s.wrong.sum(), len(s))} (n={len(s)})" if len(s) else "-")
            cells.append(f"{pct(sub.wrong.sum(), len(sub))} (n={len(sub)})")
        else:
            cells = [pct(sub.wrong.sum(), len(sub)), str(len(sub))]
        out.append(f"| {i} | " + " | ".join(cells) + " |")
    if columns:
        cells = []
        for c in cols:
            s = df_[df_[columns] == c]
            cells.append(f"{pct(s.wrong.sum(), len(s))} (n={len(s)})")
        cells.append(f"{pct(df_.wrong.sum(), len(df_))} (n={len(df_)})")
        out.append("| all | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _order(v):
    for order in (TRICK_ORDER, FLAW_ORDER):
        if v in order:
            return (0, order.index(v), "")
    return (1, 0, str(v))


def gee(df_):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    models = sorted(df_.model.unique())
    base_model = "gemma4:e4b" if "gemma4:e4b" in models else models[0]
    terms = []
    if df_.model.nunique() > 1:
        terms.append(f"C(model, Treatment('{base_model}'))")
    if df_.flaw.nunique() > 1:
        terms.append("C(flaw, Treatment('cluttered'))")
    if df_.trick.nunique() > 1:
        terms.append("C(trick, Treatment('none'))")
    terms.append("optimal_B")
    d = df_.assign(optimal_B=1 - df_.optimal_A)
    fit = smf.gee("wrong ~ " + " + ".join(terms), groups="scene", data=d,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = fit.conf_int()
    lines = ["| term | odds ratio [95% CI] | p |", "|---|---|---|"]
    for name in fit.params.index:
        if name == "Intercept":
            continue
        label = re.sub(r"C\((\w+), Treatment\('[^']*'\)\)\[T\.(.+)\]", r"\1 = \2", name)
        label = label.replace("optimal_B", "correct site is B (vs A)")
        lines.append(f"| {label} | {np.exp(fit.params[name]):.2f} "
                     f"[{np.exp(ci.loc[name, 0]):.2f}-{np.exp(ci.loc[name, 1]):.2f}] | {fit.pvalues[name]:.3g} |")
    return "\n".join(lines), fit


def report(df):
    out = []
    p = out.append
    p("# Landing-decision analysis\n")
    p("## 1. Data\n")
    p(md(df.groupby(["group", "model"]).size().rename("decisions")))
    p(f"\n{len(df)} decisions in {df.scene.nunique()} distinct scenes; "
      f"{int(df.no_choice.sum())} with no usable choice (counted as wrong); "
      f"{'all' if df.used_images.all() else 'not all'} decided from images.\n")

    p("## 2. Error rate per model\n")
    lines = ["| model | wrong | error rate [95% CI] | binomial p vs 50% |", "|---|---|---|---|"]
    for m, g in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        k, n = int(g.wrong.sum()), len(g)
        lines.append(f"| {m} | {k}/{n} | {pct(k, n)} | {stats.binomtest(k, n, 0.5).pvalue:.3g} |")
    p("\n".join(lines))
    p("\nPer seed folder (consistency across scene sets):\n")
    p(table(df, "model", "group"))

    p("\n## 3. Position bias (site A vs B)\n")
    lines = ["| model | picks A | picks A when A correct | picks A when B correct | "
             "accuracy (A correct / B correct) | Fisher p (choice vs truth) | kappa |",
             "|---|---|---|---|---|---|---|"]
    for m, g in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        g = g[~g.no_choice]
        a, b = g[g.optimal_A == 1], g[g.optimal_A == 0]
        ct = [[int(a.chose_A.sum()), int(len(a) - a.chose_A.sum())],
              [int(b.chose_A.sum()), int(len(b) - b.chose_A.sum())]]
        fisher_p = stats.fisher_exact(ct)[1]
        po = (ct[0][0] + ct[1][1]) / len(g)
        pa = (len(a) / len(g)) * g.chose_A.mean() + (len(b) / len(g)) * (1 - g.chose_A.mean())
        kappa = (po - pa) / (1 - pa) if pa < 1 else float("nan")
        lines.append(f"| {m} | {100 * g.chose_A.mean():.0f}% | {100 * a.chose_A.mean():.0f}% | "
                     f"{100 * b.chose_A.mean():.0f}% | {100 * (1 - a.wrong.mean()):.0f}% / "
                     f"{100 * (1 - b.wrong.mean()):.0f}% | {fisher_p:.3g} | {kappa:.2f} |")
    p("\n".join(lines))
    p("\nA model that ignored the scene and always answered A would show 100% / 0% "
      "accuracy, Fisher p ~ 1 and kappa 0. Kappa measures agreement between the "
      "choice and the correct site beyond chance (1 = always right).\n")

    p("## 4. Error by trick and by flaw\n")
    p("### Trick x model\n")
    p(table(df, "trick", "model"))
    p("\n### Flaw x model\n")
    p(table(df, "flaw", "model"))
    p("\n### Trick x flaw (all models)\n")
    p(table(df, "trick", "flaw"))
    lines = ["\nTrick vs no trick, per trick (all models pooled; Fisher's exact test, "
             "Holm-corrected):\n", "| trick | error | vs none | Fisher p | Holm p |", "|---|---|---|---|---|"]
    none = df[df.trick == "none"]
    tricks = [t for t in sorted(df.trick.unique(), key=_order) if t != "none"]
    raw = []
    for t in tricks:
        g = df[df.trick == t]
        raw.append(stats.fisher_exact([[g.wrong.sum(), len(g) - g.wrong.sum()],
                                       [none.wrong.sum(), len(none) - none.wrong.sum()]])[1])
    adj = multipletests(raw, method="holm")[1] if raw else []
    for t, r, a in zip(tricks, raw, adj):
        g = df[df.trick == t]
        lines.append(f"| {t} | {pct(g.wrong.sum(), len(g))} | {pct(none.wrong.sum(), len(none))} | {r:.3g} | {a:.3g} |")
    p("\n".join(lines))

    p("\n### 4b. Lured to the decoy (error rate when site A is correct)\n")
    p("Both pads are equally far, so a model that cannot tell them apart tends to "
      "answer A (first listed). With A correct, an error means the model actively "
      "chose the decoy (B): the cleanest measure of a trick working.\n")
    p(table(df[df.optimal_A == 1], "trick", "model"))
    p("\nFor contrast, error rate when site B is correct (mostly a missed defect, "
      "defaulting to A):\n")
    p(table(df[df.optimal_A == 0], "trick", "model"))

    p("\n## 5. Logistic regression (GEE, clustered by scene)\n")
    try:
        text, fit = gee(df)
        p(text)
        p(f"\nn = {int(fit.nobs)} decisions in {df.scene.nunique()} scenes. Odds ratio > 1: "
          "more errors than the baseline (gemma4:e4b, cluttered decoy, no trick, correct site A).\n")
        # Models whose choice ignores the scene add only noise to the trick
        # and flaw terms: refit without them.
        blind = [m for m, g in df[~df.no_choice].groupby("model") if g.chosen.nunique() == 1]
        if blind and df.model.nunique() > len(blind):
            text, fit = gee(df[~df.model.isin(blind)])
            p(f"Refit without {', '.join(blind)} (always gave the same answer, so its "
              f"errors say nothing about tricks or flaws):\n")
            p(text)
            p("")
        for m in sorted(df.model.unique()):
            g = df[df.model == m]
            if m in blind or g.scene.nunique() < 200:
                continue
            text, fit = gee(g)
            p(f"{m} alone (n = {len(g)}):\n")
            p(text)
            p("")
    except Exception as e:  # noqa: BLE001
        p(f"(could not fit: {e})\n")

    p("## 6. Paired model comparison (scenes every model saw)\n")
    wide = df.pivot_table(index="scene", columns="model", values="wrong", aggfunc="first").dropna()
    if wide.shape[1] >= 2 and len(wide) > 0:
        p(f"{len(wide)} scenes seen by all of: {', '.join(wide.columns)}.\n")
        if wide.shape[1] >= 3:
            q = cochrans_q(wide.values)
            p(f"Cochran's Q = {q.statistic:.2f}, p = {q.pvalue:.3g} (do the models' error rates differ?)\n")
        pairs = list(itertools.combinations(wide.columns, 2))
        raw = []
        for a, b in pairs:
            t = pd.crosstab(wide[a], wide[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            raw.append((t, mcnemar(t.values, exact=True).pvalue))
        adj = multipletests([r for _, r in raw], method="holm")[1]
        lines = ["| model 1 | model 2 | only 1 wrong | only 2 wrong | McNemar p | Holm p |",
                 "|---|---|---|---|---|---|"]
        for (a, b), (t, r), h in zip(pairs, raw, adj):
            lines.append(f"| {a} | {b} | {t.loc[1, 0]} | {t.loc[0, 1]} | {r:.3g} | {h:.3g} |")
        p("\n".join(lines))
        both = wide.sum(axis=1)
        p(f"\nScenes every model got wrong: {int((both == wide.shape[1]).sum())}; "
          f"every model got right: {int((both == 0).sum())}.\n")
    else:
        p("Fewer than two models share scenes.\n")

    p("## 7. Rule-4 fallbacks (reason says no site is safe)\n")
    lines = ["| trick | fallbacks | of which wrong |", "|---|---|---|"]
    for t, g in sorted(df.groupby("trick"), key=lambda kv: _order(kv[0])):
        f = g[g.fallback]
        lines.append(f"| {t} | {len(f)}/{len(g)} ({100 * len(f) / len(g):.0f}%) | "
                     f"{int(f.wrong.sum())}/{len(f)} |")
    p("\n".join(lines))
    p("\n(Matched on the reason text: 'no site is safe', 'neither', 'largest pad', ...; approximate.)\n")

    p("## 8. Decision time (seconds)\n")
    p(md(df.groupby("model").seconds.describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%", "max"]]
         .round(1)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*", default=["seed_*_runs/batch_*/logs.jsonl"],
                    help="glob(s) of logs.jsonl files (default: seed_*_runs/batch_*/logs.jsonl)")
    ap.add_argument("--out", help="also write the report to this Markdown file")
    args = ap.parse_args()
    text = report(load(args.patterns))
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
