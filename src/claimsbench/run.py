"""Run the benchmark on both datasets and write results.json, results.md and sample memos."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from .flags import make_flags, flag_table, TAXONOMY
from .memo import build_memo, top_contributions
from .metrics import (best_k, lift_at_k, net_benefit, precision_at_k, recall_at_k, summary)
from .model import Calibrated, build_gbm, build_logit, rule_score, split3, with_flags

KS = (0.05, 0.10, 0.20)
REVIEW_COST = 400.0      # assumption: dollars per investigator review
ASSUMED_LOSS = 8000.0    # assumption for datasets with no claim amount
SEEDS = (0, 1, 2, 3, 4)
# columns whose removal tests whether the signal is real. Found by looking at the data, see README.
ABLATIONS = {"auto_claims_us": {"no hobbies": ["insured_hobbies"],
                                "no hobbies, no severity": ["insured_hobbies", "incident_severity"]}}


def run_seed(name, X, y, F, seed):
    spec = D.SPECS[name]
    amt = X[spec.amount_col].astype(float) if spec.amount_col else pd.Series(ASSUMED_LOSS, index=X.index)
    base_X = X.drop(columns=list(spec.drop))
    Z = with_flags(base_X, F)
    Ztr, Zca, Zte, ytr, yca, yte = split3(Z, y, seed)
    Ftr, Fca, Fte = F.loc[Ztr.index], F.loc[Zca.index], F.loc[Zte.index]
    out, scores = {}, {}
    scores["rules"] = rule_score(Fte) + 1e-6 * np.random.default_rng(seed).random(len(Fte))
    scores["random"] = np.random.default_rng(seed + 99).random(len(Zte))
    models = {}
    for key, builder in (("logit", build_logit), ("gbm", build_gbm)):
        m = Calibrated(builder(Ztr)).fit(Ztr, ytr, Zca, yca)
        scores[key] = m.predict(Zte) + 1e-9 * m.raw(Zte)  # isotonic ties broken by raw score
        scores[key + "_raw"] = m.raw(Zte)
        models[key] = m
    loss_ca = amt.loc[Zca.index].to_numpy()
    loss_te = amt.loc[Zte.index].to_numpy()
    for key in ("rules", "random", "logit", "gbm"):
        r = {}
        for k in KS:
            r[f"p@{int(k*100)}"] = precision_at_k(yte, scores[key], k)
            r[f"lift@{int(k*100)}"] = lift_at_k(yte, scores[key], k)
            r[f"recall@{int(k*100)}"] = recall_at_k(yte, scores[key], k)
        # k chosen on calibration split only
        if key in ("logit", "gbm"):
            ca_scores = models[key].predict(Zca) + 1e-9 * models[key].raw(Zca)
        elif key == "rules":
            ca_scores = rule_score(Fca) + 1e-6 * np.random.default_rng(seed + 5).random(len(Fca))
        else:
            ca_scores = np.random.default_rng(seed + 7).random(len(Fca))
        k_star = best_k(yca, ca_scores, loss_ca, REVIEW_COST)
        r["k_star"] = k_star
        r["net_at_k_star"] = net_benefit(yte, scores[key], k_star, loss_te, REVIEW_COST)
        r["net_at_10"] = net_benefit(yte, scores[key], 0.10, loss_te, REVIEW_COST)
        r["net_review_all"] = net_benefit(yte, scores[key], 1.0, loss_te, REVIEW_COST)
        if key in ("logit", "gbm"):
            r.update(summary(yte, scores[key]))
            r["roc_auc_raw"] = summary(yte, scores[key + "_raw"])["roc_auc"]
            r["brier_raw"] = summary(yte, np.clip(scores[key + "_raw"], 0, 1))["brier"]
            r["ece_raw"] = summary(yte, np.clip(scores[key + "_raw"], 0, 1))["ece"]
        else:
            from sklearn.metrics import roc_auc_score, average_precision_score
            r["roc_auc"] = float(roc_auc_score(yte, scores[key]))
            r["pr_auc"] = float(average_precision_score(yte, scores[key]))
        out[key] = r
    # ablation: gbm with named columns removed
    for label, cols in ABLATIONS.get(name, {}).items():
        A = Z.drop(columns=cols)
        Atr, Aca, Ate = A.loc[Ztr.index], A.loc[Zca.index], A.loc[Zte.index]
        ma = Calibrated(build_gbm(Atr)).fit(Atr, ytr, Aca, yca)
        from sklearn.metrics import roc_auc_score as _auc
        out.setdefault("ablation_gbm_auc", {})[label] = float(_auc(yte, ma.raw(Ate)))
        out.setdefault("ablation_gbm_p@10", {})[label] = precision_at_k(yte, ma.raw(Ate), 0.10)
    # permutation sanity check: shuffled labels should give AUC near 0.5
    ysh = y.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    ysh.index = y.index
    Z2tr, Z2ca, Z2te, y2tr, y2ca, y2te = split3(Z, ysh, seed)
    m = Calibrated(build_logit(Z2tr)).fit(Z2tr, y2tr, Z2ca, y2ca)
    from sklearn.metrics import roc_auc_score
    out["shuffled_label_auc"] = float(roc_auc_score(y2te, m.raw(Z2te)))
    return out, models, (Ztr, Zca, Zte, ytr, yca, yte), scores


def aggregate(runs):
    keys = runs[0].keys()
    agg = {}
    for k in keys:
        if isinstance(runs[0][k], dict):
            agg[k] = {m: (float(np.mean([r[k][m] for r in runs])), float(np.std([r[k][m] for r in runs])))
                      for m in runs[0][k]}
        else:
            agg[k] = (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
    return agg


def fmt(t, pct=False, money=False):
    m, s = t
    if money:
        return f"${m:,.0f} ± {s:,.0f}"
    return f"{m:.1%} ± {s:.1%}" if pct else f"{m:.3f} ± {s:.3f}"


def write_memos(name, X, y, F, models, parts, scores, out_dir, n_memos=3):
    Ztr, Zca, Zte, ytr, yca, yte = parts
    m = models["logit"]
    p = scores["logit"]
    order = np.argsort(-p, kind="stable")[:n_memos]
    k_share = 0.10
    memos = []
    for rank0, i in enumerate(order):
        idx = Zte.index[i]
        trig = [c for c in F.columns if F.loc[idx, c] and F[c].mean() <= 0.9]  # skip flags that fire on >90% of claims
        drivers = top_contributions(m.base, Zte.iloc[[i]])
        txt = build_memo(f"{name}#{idx}", float(p[i]), float(ytr.mean()), rank0 + 1, len(Zte),
                         trig, drivers, k_share)
        txt += f"\n(Held-out label for this claim: {'fraud' if yte.iloc[i] else 'not fraud'}.)"
        memos.append(txt)
    (out_dir / f"memos_{name}.txt").write_text("\n\n---\n\n".join(memos) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "samples"))
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    out_dir.mkdir(exist_ok=True)
    results, md = {}, ["# Results", "", f"Mean ± std over {len(SEEDS)} random stratified 60/20/20 splits "
                       "(train / calibration / test). Every number is measured on the test split.", ""]
    for name in D.SPECS:
        X, y = D.load(name)
        F = make_flags(name, X)
        runs, last = [], None
        for s in SEEDS:
            r, models, parts, scores = run_seed(name, X, y, F, s)
            runs.append(r)
            last = (models, parts, scores)
        agg = aggregate(runs)
        ft = flag_table(F, y)
        ft.to_csv(out_dir / f"flag_lift_{name}.csv", index=False)
        write_memos(name, X, y, F, *last, out_dir)
        results[name] = dict(n=len(y), fraud_rate=float(y.mean()), metrics=agg)
        md += [f"## {name}", "", f"{len(y):,} claims, fraud rate {y.mean():.1%}. "
               f"Test split has about {int(len(y)*0.2):,} claims and {int(round(y.sum()*0.2))} fraud cases.", ""]
        md += ["| Model | ROC-AUC | PR-AUC | p@5% | p@10% | p@20% | lift@10% | recall@20% |", "|---|---|---|---|---|---|---|---|"]
        for k in ("random", "rules", "logit", "gbm"):
            m = agg[k]
            md.append(f"| {k} | {fmt(m['roc_auc'])} | {fmt(m['pr_auc'])} | {fmt(m['p@5'], True)} | "
                      f"{fmt(m['p@10'], True)} | {fmt(m['p@20'], True)} | {m['lift@10'][0]:.2f}x | "
                      f"{fmt(m['recall@20'], True)} |")
        md += ["", "Calibration (test split):", "", "| Model | Brier raw | Brier isotonic | ECE raw | ECE isotonic |", "|---|---|---|---|---|"]
        for k in ("logit", "gbm"):
            m = agg[k]
            md.append(f"| {k} | {fmt(m['brier_raw'])} | {fmt(m['brier'])} | {fmt(m['ece_raw'])} | {fmt(m['ece'])} |")
        md += ["", f"Cost-weighted view (review cost ${REVIEW_COST:,.0f} per claim; "
               + ("loss avoided = the claim amount of each caught fraud" if D.SPECS[name].amount_col
                  else f"loss avoided = assumed ${ASSUMED_LOSS:,.0f} per caught fraud") + "). "
               "Review share k* is chosen on the calibration split, then scored on test. Dollars are per test split.", "",
               "| Policy | k* | Net benefit |", "|---|---|---|"]
        md.append(f"| review everything | 100% | {fmt(agg['logit']['net_review_all'], money=True)} |")
        for k in ("random", "rules", "logit", "gbm"):
            m = agg[k]
            md.append(f"| {k} | {m['k_star'][0]:.0%} | {fmt(m['net_at_k_star'], money=True)} |")
        if "ablation_gbm_auc" in agg:
            md += ["", "Ablation (gbm, columns removed):", "", "| Removed | ROC-AUC | p@10% |", "|---|---|---|"]
            for lab in agg["ablation_gbm_auc"]:
                md.append(f"| {lab} | {fmt(agg['ablation_gbm_auc'][lab])} | {fmt(agg['ablation_gbm_p@10'][lab], True)} |")
        md += ["", "Net benefit when the review budget is fixed at the top 10% of claims "
               "(same cost assumptions, dollars per test split):", "", "| Policy | Net at 10% |", "|---|---|"]
        for k in ("random", "rules", "logit", "gbm"):
            md.append(f"| {k} | {fmt(agg[k]['net_at_10'], money=True)} |")
        md += ["", f"Shuffled-label check (logit AUC when labels are randomly permuted, should be near 0.5): "
               f"{fmt(agg['shuffled_label_auc'])}.", "", "Flag lift (all claims, descriptive):", "",
               "| Flag | Evidence | Flagged | Fraud rate | Lift |", "|---|---|---|---|---|"]
        for _, r in ft.iterrows():
            if r.n_flagged == 0:
                md.append(f"| {r.flag} | {r.evidence} | 0 | n/a | n/a |")
                continue
            md.append(f"| {r.flag} | {r.evidence} | {r.n_flagged} ({r.share:.1%}) | {r.fraud_rate:.1%} | {r.lift:.2f}x |")
        md.append("")
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
