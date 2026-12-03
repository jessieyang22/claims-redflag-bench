"""Investigator-style memo for one flagged claim."""
import numpy as np
import pandas as pd

from .flags import TAXONOMY


def top_contributions(pipe, row: pd.DataFrame, n: int = 3):
    """Largest positive logit contributions for one row, mapped back to raw column names."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    xt = pre.transform(row)
    xt = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
    contrib = xt[0] * clf.coef_[0]
    names = pre.get_feature_names_out()
    order = np.argsort(-contrib)
    out = []
    for i in order:
        if contrib[i] <= 0 or len(out) >= n:
            break
        nm = names[i].split("__", 1)[1]
        if nm.startswith("flag_"):
            continue
        out.append((nm, float(contrib[i])))
    return out


def build_memo(claim_id, score: float, base_rate: float, rank: int, total: int,
               triggered: list, drivers: list, k_share: float) -> str:
    lines = [f"CLAIM {claim_id}  |  triage rank {rank} of {total} (top {rank / total:.2%})",
             f"Calibrated fraud likelihood: {score:.0%} vs {base_rate:.0%} portfolio base rate "
             f"({score / base_rate:.1f}x).",
             ""]
    if triggered:
        lines.append("Red flags present:")
        for t in triggered:
            d = TAXONOMY[t]
            lines.append(f"- {d['label']} ({d['scheme']}; evidence: {d['evidence']}). Next step: {d['check']}")
    else:
        lines.append("No taxonomy red flags fired. The score comes from model patterns only.")
    if drivers:
        lines.append("")
        lines.append("Largest model drivers: " + ", ".join(f"{n}" for n, _ in drivers) + ".")
    lines += ["",
              f"Why it is in the queue: the review budget is the top {k_share:.0%} of claims.",
              "This is a triage signal, not a finding of fraud. An adjuster decides."]
    return "\n".join(lines)
