import os
import pandas as pd
import numpy as np

DATA_RAW = "data/raw"
DATA_PROCESSED = "data/processed"
RESULTS_DIR = "results"

os.makedirs(DATA_PROCESSED, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

OUT_FULL = os.path.join(DATA_PROCESSED, "board_month_panel_full.csv")
OUT_MODEL = os.path.join(DATA_PROCESSED, "board_month_panel_model.csv")
OUT_REPORT = os.path.join(RESULTS_DIR, "preprocessing_summary.txt")


def load_ae() -> pd.DataFrame:
    path = os.path.join(DATA_RAW, "monthly_ae_activity_202511.csv")
    df = pd.read_csv(path)

    df["hb_code"] = df["HBT"].astype(str).str.strip()
    df["month"] = pd.to_datetime(df["Month"].astype(str), format="%Y%m", errors="coerce").dt.to_period("M")

    if "AttendanceCategory" in df.columns:
        df = df[df["AttendanceCategory"].astype(str).str.lower() == "all"].copy()

    df["NumberOfAttendancesAll"] = pd.to_numeric(df["NumberOfAttendancesAll"], errors="coerce")
    df["NumberWithin4HoursAll"] = pd.to_numeric(df["NumberWithin4HoursAll"], errors="coerce")

    g = df.groupby(["hb_code", "month"], as_index=False).agg(
        ae_attendances=("NumberOfAttendancesAll", "sum"),
        ae_within4=("NumberWithin4HoursAll", "sum"),
    )

    g["ae_pct_within4"] = np.where(
        g["ae_attendances"] > 0,
        (g["ae_within4"] / g["ae_attendances"]) * 100.0,
        np.nan,
    )

    return g


def load_beds_monthly() -> pd.DataFrame:
    path = os.path.join(DATA_RAW, "beds_by_nhs_board_of_treatment_and_specialty.csv")
    df = pd.read_csv(path)

    df["hb_code"] = df["HB"].astype(str).str.strip()
    df["quarter"] = pd.PeriodIndex(df["Quarter"].astype(str).str.strip(), freq="Q")

    if "Location" in df.columns and "HB" in df.columns:
        df = df[df["Location"].astype(str) == df["HB"].astype(str)].copy()

    df["AverageAvailableStaffedBeds"] = pd.to_numeric(df["AverageAvailableStaffedBeds"], errors="coerce")
    df["AverageOccupiedBeds"] = pd.to_numeric(df["AverageOccupiedBeds"], errors="coerce")

    q = df.groupby(["hb_code", "quarter"], as_index=False).agg(
        beds_avail=("AverageAvailableStaffedBeds", "sum"),
        beds_occ=("AverageOccupiedBeds", "sum"),
    )

    q["beds_occupancy_pct"] = np.where(
        q["beds_avail"] > 0,
        (q["beds_occ"] / q["beds_avail"]) * 100.0,
        np.nan,
    )

    rows = []
    for _, r in q.iterrows():
        start_m = r["quarter"].asfreq("M", "start")
        months = pd.period_range(start_m, periods=3, freq="M")
        for m in months:
            rows.append(
                {
                    "hb_code": r["hb_code"],
                    "month": m,
                    "beds_occupancy_pct": r["beds_occupancy_pct"],
                }
            )

    beds_m = pd.DataFrame(rows)
    return beds_m


def load_delayed_scotland_monthly() -> pd.DataFrame:
    path = os.path.join(DATA_RAW, "2025-11_delayed-discharge-beddays-council-area.csv")
    df = pd.read_csv(path)

    df["month"] = pd.to_datetime(df["MonthOfDelay"].astype(str), format="%Y%m", errors="coerce").dt.to_period("M")
    df["NumberOfDelayedBedDays"] = pd.to_numeric(df["NumberOfDelayedBedDays"], errors="coerce")

    if "ReasonForDelay" in df.columns:
        df = df[df["ReasonForDelay"].astype(str).str.lower() == "all delay reasons"].copy()
    if "AgeGroup" in df.columns:
        df = df[df["AgeGroup"].astype(str).str.lower() == "18plus"].copy()

    g = df.groupby("month", as_index=False).agg(
        delayed_beddays_scotland=("NumberOfDelayedBedDays", "sum")
    )
    return g



def build_full_panel() -> pd.DataFrame:
    ae = load_ae()
    beds = load_beds_monthly()
    delay = load_delayed_scotland_monthly()

    panel = ae.merge(beds, on=["hb_code", "month"], how="left")
    panel = panel.merge(delay, on="month", how="left")

    panel = panel.sort_values(["hb_code", "month"]).reset_index(drop=True)

    panel["beds_occupancy_pct"] = panel.groupby("hb_code")["beds_occupancy_pct"].ffill()

    return panel


def trim_to_overlap(panel: pd.DataFrame, required_cols: list) -> pd.DataFrame:

    starts = {}
    for col in required_cols:
        first_m = panel.loc[panel[col].notna(), "month"].min()
        starts[col] = first_m

    overlap_start = max([m for m in starts.values() if pd.notna(m)])
    trimmed = panel[panel["month"] >= overlap_start].copy()
    trimmed = trimmed.dropna(subset=required_cols).copy()

    return trimmed, starts, overlap_start


def write_report(full_panel: pd.DataFrame, model_panel: pd.DataFrame, starts: dict, overlap_start):
    def miss_pct(df):
        return (df.isna().mean() * 100).sort_values(ascending=False)

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("=== PREPROCESSING SUMMARY (Board × Month) ===\n\n")

        f.write("FULL PANEL (may contain NaNs due to different dataset coverage)\n")
        f.write(f"- Rows: {full_panel.shape[0]}, Cols: {full_panel.shape[1]}\n")
        f.write(f"- Month range: {full_panel['month'].min()} to {full_panel['month'].max()}\n")
        f.write(f"- Unique boards: {full_panel['hb_code'].nunique()}\n\n")

        f.write("MODEL PANEL (trimmed overlap window; ready for modelling)\n")
        f.write(f"- Rows: {model_panel.shape[0]}, Cols: {model_panel.shape[1]}\n")
        f.write(f"- Month range: {model_panel['month'].min()} to {model_panel['month'].max()}\n")
        f.write(f"- Unique boards: {model_panel['hb_code'].nunique()}\n\n")

        f.write("First available month per required column (any board):\n")
        for k, v in starts.items():
            f.write(f"- {k}: {v}\n")
        f.write(f"\nOverlap start month used: {overlap_start}\n\n")

        f.write("Top missing % (FULL PANEL):\n")
        f.write(miss_pct(full_panel).head(15).to_string())
        f.write("\n\nTop missing % (MODEL PANEL):\n")
        f.write(miss_pct(model_panel).head(15).to_string())
        f.write("\n\nColumns:\n")
        f.write(", ".join(full_panel.columns.tolist()))
        f.write("\n")

if __name__ == "__main__":

    full_panel = build_full_panel()

    full_panel.to_csv(OUT_FULL, index=False)
    print("Saved FULL panel:", OUT_FULL)
    print("FULL rows/cols:", full_panel.shape)

    required = ["ae_pct_within4", "beds_occupancy_pct", "delayed_beddays_scotland"]
    model_panel, starts, overlap_start = trim_to_overlap(full_panel, required)

    model_panel.to_csv(OUT_MODEL, index=False)
    print("Saved MODEL panel:", OUT_MODEL)
    print("MODEL rows/cols:", model_panel.shape)
    print("Overlap start month:", overlap_start)

    write_report(full_panel, model_panel, starts, overlap_start)
    print("Saved report:", OUT_REPORT)