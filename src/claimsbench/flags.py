"""Red-flag taxonomy and rule flags.

Each flag has an evidence level.
  scheme-linked: the flag is a signature of a scheme described in a cited public source.
  heuristic: common investigator rule of thumb; no cited page lists it as a flag.
The benchmark tests every flag against the labels, so weak flags show up as weak.
"""
import pandas as pd

TAXONOMY = {
    "NO_POLICE_REPORT": dict(
        label="No police report on file",
        scheme="Staged accident",
        evidence="scheme-linked",
        source="DOJ EDNY 2015 staged accident conspiracy; III background on insurance fraud",
        check="Ask for the police report number or the reason none was filed."),
    "NO_WITNESS": dict(
        label="No independent witness",
        scheme="Phantom passengers / staged accident",
        evidence="scheme-linked",
        source="DOJ NDNY Utica staged crash; DOJ EDNY 2015",
        check="Interview all occupants separately and compare accounts."),
    "NEW_POLICY_CLAIM": dict(
        label="Loss soon after policy start",
        scheme="Post-bind loss / premium leakage",
        evidence="heuristic",
        source="III background (premium leakage is a related underwriting problem)",
        check="Check bind date, prior carrier and prior losses."),
    "RECENT_ADDRESS_CHANGE": dict(
        label="Recent address change before claim",
        scheme="Identity or garaging misstatement",
        evidence="heuristic",
        source="III background (false garaging, $2.9B premium leakage, Verisk 2017)",
        check="Confirm garaging address and residency."),
    "CLAIM_PADDING": dict(
        label="Many supplements or inflated injury share",
        scheme="Claim padding",
        evidence="scheme-linked",
        source="III background (padding claims)",
        check="Compare supplements and invoices with photos and estimates."),
    "REPEAT_CLAIMANT": dict(
        label="Several prior claims",
        scheme="Repeat claimant / claim ring",
        evidence="scheme-linked",
        source="DOJ EDNY 2015 (same conspirators reused across staged crashes)",
        check="Run prior-claims and party-link search (for example ISO ClaimSearch)."),
    "AT_FAULT_INSURED": dict(
        label="Insured is at fault",
        scheme="Staged accident (insured arranges own loss)",
        evidence="heuristic",
        source="DOJ EDNY 2015 (conspirators strike or are struck by each other)",
        check="Look for links between the two drivers."),
    "ODD_HOUR": dict(
        label="Incident late at night",
        scheme="Staged accident / vehicle burn",
        evidence="heuristic",
        source="none cited",
        check="Ask what the insured was doing; look for cameras or toll data."),
    "SEVERE_NO_RESPONDER": dict(
        label="Major damage, no authorities contacted",
        scheme="Exaggerated or staged loss",
        evidence="heuristic",
        source="none cited",
        check="Verify damage with photos and a field inspection."),
    "HIGH_CLAIM_TO_PREMIUM": dict(
        label="Claim very large vs annual premium",
        scheme="Claim padding",
        evidence="heuristic",
        source="III background (padding claims)",
        check="Review the estimate line by line."),
    "SHORT_TENURE": dict(
        label="Customer for 2 years or less",
        scheme="Post-bind loss",
        evidence="heuristic",
        source="none cited",
        check="Check prior carrier history."),
    "INJURY_NO_POLICE": dict(
        label="Injury claim with no police report",
        scheme="Phantom passengers / false injury",
        evidence="scheme-linked",
        source="DOJ NDNY Utica phantom passengers",
        check="Get medical records and confirm who was in the vehicle."),
}


def flags_auto_claims_us(X: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=X.index)
    nopol = X["police_report_available"].isin(["NO", "?"])
    f["NO_POLICE_REPORT"] = nopol
    f["NO_WITNESS"] = X["witnesses"] == 0
    f["SHORT_TENURE"] = X["months_as_customer"] <= 24
    f["ODD_HOUR"] = (X["incident_hour_of_the_day"] <= 5) | (X["incident_hour_of_the_day"] >= 22)
    f["SEVERE_NO_RESPONDER"] = (X["incident_severity"].isin(["Major Damage", "Total Loss"])
                                & (X["authorities_contacted"] == "None"))
    f["HIGH_CLAIM_TO_PREMIUM"] = X["total_claim_amount"] / X["policy_annual_premium"] > 60
    f["CLAIM_PADDING"] = X["injury_claim"] / X["total_claim_amount"].clip(lower=1) > 0.25
    f["INJURY_NO_POLICE"] = nopol & (X["bodily_injuries"] >= 1)
    return f.astype(bool)


def flags_vehicle_claims(X: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=X.index)
    f["NO_POLICE_REPORT"] = X["PoliceReportFiled"] == "No"
    f["NO_WITNESS"] = X["WitnessPresent"] == "No"
    f["NEW_POLICY_CLAIM"] = X["Days_Policy_Claim"].isin(["none", "8 to 15", "15 to 30"])
    f["RECENT_ADDRESS_CHANGE"] = X["AddressChange_Claim"].isin(["under 6 months", "1 year"])
    f["CLAIM_PADDING"] = X["NumberOfSuppliments"].isin(["3 to 5", "more than 5"])
    f["REPEAT_CLAIMANT"] = X["PastNumberOfClaims"].isin(["2 to 4", "more than 4"])
    f["AT_FAULT_INSURED"] = X["Fault"] == "Policy Holder"
    return f.astype(bool)


FLAGGERS = {"auto_claims_us": flags_auto_claims_us, "vehicle_claims": flags_vehicle_claims}


def make_flags(name: str, X: pd.DataFrame) -> pd.DataFrame:
    return FLAGGERS[name](X)


def flag_table(F: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per-flag prevalence, fraud rate when flagged, lift over base rate."""
    base = y.mean()
    rows = []
    for c in F.columns:
        m = F[c]
        n = int(m.sum())
        rate = float(y[m].mean()) if n else float("nan")
        rows.append(dict(flag=c, evidence=TAXONOMY[c]["evidence"], n_flagged=n,
                         share=n / len(F), fraud_rate=rate, lift=rate / base if n else float("nan")))
    return pd.DataFrame(rows).sort_values("lift", ascending=False)
