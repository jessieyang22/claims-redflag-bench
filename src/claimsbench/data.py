"""Loading and dataset specs. Each dataset has an id column to drop and a label column."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Spec:
    name: str
    file: str
    label: str
    positive: object
    drop: tuple
    amount_col: str | None  # claim amount if the data has one


SPECS = {
    "auto_claims_us": Spec(
        "auto_claims_us", "insurance_claims.csv", "fraud_reported", "Y",
        ("policy_number", "insured_zip", "incident_location", "policy_bind_date", "incident_date"),
        "total_claim_amount"),
    "vehicle_claims": Spec(
        "vehicle_claims", "vehicle_claims.csv", "FraudFound_P", 1,
        ("PolicyNumber", "RepNumber"), None),
}


def load(name: str, data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw feature frame and 0/1 label. 'None' strings stay as text, not NaN."""
    spec = SPECS[name]
    df = pd.read_csv(data_dir / spec.file, encoding="utf-8-sig",
                     keep_default_na=False, na_values=[""])
    y = (df[spec.label] == spec.positive).astype(int)
    X = df.drop(columns=[spec.label])
    return X.reset_index(drop=True), y.reset_index(drop=True)
