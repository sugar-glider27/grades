from pathlib import Path
import pandas as pd


def normalize_login(value):
    if pd.isna(value):
        return None
    return str(value).strip().lower().split("@")[0]


def process_exam(exam, canvas_csv, scores_csv, output_csv=None):
    canvas_csv = Path(canvas_csv)
    scores_csv = Path(scores_csv)
    output_csv = (
        Path(output_csv) if output_csv is not None
        else canvas_csv.parent / f"canvas_{exam}_updated.csv"
    )

    for path in (canvas_csv, scores_csv):
        if not path.exists():
            raise FileNotFoundError(path)

    canvas = pd.read_csv(canvas_csv)
    scores = pd.read_csv(scores_csv)

    canvas["_login"] = canvas["SIS Login ID"].map(normalize_login)
    scores["_login"] = scores["Email"].map(normalize_login)

    exam_columns = [
        col for col in canvas.columns
        if exam.lower() in str(col).lower()
    ]
    if len(exam_columns) != 1:
        raise ValueError(
            f"Expected exactly one Canvas column containing '{exam}', "
            f"but found {exam_columns}"
        )
    exam_col = exam_columns[0]

    max_values = scores["Max Points"].dropna().unique()
    if len(max_values) != 1:
        raise ValueError(f"Could not determine a unique max score: {max_values}")
    max_points = max_values[0]

    # Canvas export's first data row (no login) is "Points Possible"
    canvas_max = pd.to_numeric(
        canvas.loc[canvas["_login"].isna(), exam_col], errors="coerce"
    ).dropna().unique()
    if len(canvas_max) != 1 or canvas_max[0] != max_points:
        raise ValueError(
            f"Canvas '{exam_col}' is out of {list(canvas_max)} points, "
            f"but Gradescope is out of {max_points}. Fix the Canvas "
            f"assignment and re-export."
        )

    if scores["_login"].dropna().duplicated().any():
        raise ValueError("Duplicate Email in Gradescope scores.")
    # No upper bound: extra credit can push scores above the max (e.g. 28/26)
    if (scores["Total Score"].dropna() < 0).any():
        raise ValueError("Scores must not be negative.")

    # Missing/NaN rows stay blank in Canvas
    score_map = scores.dropna(subset=["_login", "Total Score"]).set_index(
        "_login"
    )["Total Score"]
    matched = canvas["_login"].isin(score_map.index)
    canvas.loc[matched, exam_col] = canvas.loc[matched, "_login"].map(score_map)

    unmatched = scores.loc[
        scores["Total Score"].notna() & ~scores["_login"].isin(canvas["_login"]),
        ["First Name", "Last Name", "Email", "Total Score"],
    ].copy()

    canvas_preview = canvas.loc[
        matched, ["Student", "SIS Login ID", exam_col]
    ].copy()

    canvas.drop(columns="_login").to_csv(output_csv, index=False)

    return {
        "exam_col": exam_col,
        "max_points": max_points,
        "unmatched": unmatched,
        "canvas_preview": canvas_preview,
        "output_csv": output_csv,
        "matched_count": int(matched.sum()),
    }
