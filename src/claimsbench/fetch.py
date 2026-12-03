"""Download the two public CSVs and verify checksums. No login needed."""
import hashlib
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
FILES = {
    "insurance_claims.csv": (
        "https://raw.githubusercontent.com/mwitiderrick/insurancedata/master/insurance_claims.csv",
        "309dae61bc98a5b3f5d137d922fe47ecf1aef1f522e0a2de373b2b21eb2b7b36",
    ),
    "vehicle_claims.csv": (
        "https://raw.githubusercontent.com/rezamosavi8740/Vehicle-Insurance-Claim-Fraud-Detection/main/data.csv",
        "914d6c63a0d5e19b81f3ac0f2e2a45c8284b0a75c87233c3e5a7dcbeb806ac23",
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(force: bool = False) -> None:
    DATA.mkdir(exist_ok=True)
    for name, (url, digest) in FILES.items():
        p = DATA / name
        if force or not p.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, p)
        ok = sha256(p) == digest
        print(f"{name}: checksum {'ok' if ok else 'MISMATCH'}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    fetch()
