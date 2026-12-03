import numpy as np
import pandas as pd
import pytest

from claimsbench import data as D
from claimsbench.flags import TAXONOMY, flag_table, make_flags
from claimsbench.memo import build_memo
from claimsbench.metrics import (best_k, ece, lift_at_k, net_benefit, precision_at_k, recall_at_k)
from claimsbench.model import Calibrated, build_logit, split3, with_flags

HAVE_DATA = all((D.DATA / s.file).exists() for s in D.SPECS.values())
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run python -m claimsbench.fetch first")


def test_precision_at_k_perfect_and_worst():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert precision_at_k(y, np.arange(10)[::-1], 0.2) == 1.0
    assert precision_at_k(y, np.arange(10), 0.2) == 0.0
    assert recall_at_k(y, np.arange(10)[::-1], 0.2) == 1.0
    assert lift_at_k(y, np.arange(10)[::-1], 0.2) == pytest.approx(5.0)


def test_ece_zero_when_calibrated():
    y = np.array([0, 0, 0, 1] * 25)
    assert ece(y, np.full(100, 0.25), bins=1) == pytest.approx(0.0)
    assert ece(y, np.full(100, 0.9), bins=1) > 0.5


def test_net_benefit_and_best_k():
    y = np.array([1, 0, 0, 0])
    score = np.array([0.9, 0.3, 0.2, 0.1])
    assert net_benefit(y, score, 0.25, 1000.0, 100.0) == pytest.approx(900.0)
    assert net_benefit(y, score, 1.0, 1000.0, 100.0) == pytest.approx(600.0)
    assert best_k(y, score, 1000.0, 100.0) <= 0.25  # one review is enough, any k that rounds to 1 claim ties


def test_split_is_disjoint_and_stratified():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=1000)})
    y = pd.Series((rng.random(1000) < 0.1).astype(int))
    tr, ca, te, ytr, yca, yte = split3(X, y, 3)
    assert not (set(tr.index) & set(ca.index)) and not (set(tr.index) & set(te.index))
    assert not (set(ca.index) & set(te.index))
    assert len(tr) + len(ca) + len(te) == 1000
    assert abs(ytr.mean() - yte.mean()) < 0.01


def test_taxonomy_complete():
    for k, v in TAXONOMY.items():
        assert v["evidence"] in ("scheme-linked", "heuristic")
        assert v["check"] and v["scheme"] and v["source"]


def test_memo_contains_required_parts():
    txt = build_memo("X1", 0.3, 0.06, 2, 100, ["NO_WITNESS"], [("Fault_Policy Holder", 0.4)], 0.1)
    assert "triage rank 2 of 100" in txt and "5.0x" in txt and "not a finding of fraud" in txt
    assert TAXONOMY["NO_WITNESS"]["label"] in txt


def test_calibrated_model_learns_planted_signal():
    rng = np.random.default_rng(1)
    n = 2000
    X = pd.DataFrame({"x": rng.normal(size=n), "c": rng.choice(["a", "b"], n)})
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-(2 * X.x - 2)))).astype(int))
    tr, ca, te, ytr, yca, yte = split3(X, y, 0)
    m = Calibrated(build_logit(tr)).fit(tr, ytr, ca, yca)
    p = m.predict(te)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(yte, p) > 0.8
    assert 0.0 <= p.min() and p.max() <= 1.0


@needs_data
@pytest.mark.parametrize("name,n,rate", [("auto_claims_us", 1000, 0.247), ("vehicle_claims", 15420, 0.0599)])
def test_datasets_load_with_expected_shape(name, n, rate):
    X, y = D.load(name)
    assert len(X) == n and abs(y.mean() - rate) < 0.001
    assert D.SPECS[name].label not in X.columns


@needs_data
@pytest.mark.parametrize("name", list(D.SPECS))
def test_flags_boolean_and_aligned(name):
    X, y = D.load(name)
    F = make_flags(name, X)
    assert len(F) == len(X) and all(F[c].dtype == bool for c in F.columns)
    assert set(F.columns) <= set(TAXONOMY)
    t = flag_table(F, y)
    assert (t["n_flagged"] >= 0).all()


@needs_data
def test_none_strings_not_parsed_as_missing():
    X, _ = D.load("auto_claims_us")
    assert (X["authorities_contacted"] == "None").sum() == 91
