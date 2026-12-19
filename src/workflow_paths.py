"""Shared paths and output rules for the March 28 workflow."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
REBUILD_DIR = OUTPUT_DIR / "rebuild"
DATASET = "merged-2026-03-28"
FINAL_REVIEWED = OUTPUT_DIR / f"{DATASET}_processed_filled_RJ.csv"
PAPER_LIST = INPUT_DIR / "paper_list-2026-03-28_labelled.csv"
MERGED = REBUILD_DIR / f"{DATASET}.csv"
PROCESSED = REBUILD_DIR / f"{DATASET}_processed.csv"
FILLED = REBUILD_DIR / f"{DATASET}_processed_filled.csv"
JUDGED = REBUILD_DIR / f"{DATASET}_processed_filled_RJ.csv"
REPORT = REBUILD_DIR / "cohens_kappa_results_comprehensive.txt"
RELEVANCE_COLUMNS = (
    "Relevance_phi-4-15b",
    "Relevance_qwen2.5-14b-it",
    "Relevance_qwen3-30b-a3b-it",
)


def project_path(value):
    """Resolve relative CLI paths against the project, independent of cwd."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def same_file(left, right):
    left, right = project_path(left), project_path(right)
    return left == right or (left.exists() and right.exists() and left.samefile(right))


def new_output_path(value, *inputs):
    """Protect the reviewed original, inputs, and previously saved outputs."""
    path = project_path(value)
    if same_file(path, FINAL_REVIEWED):
        raise ValueError("The preserved final reviewed CSV cannot be an output. Choose --output elsewhere.")
    if any(same_file(path, source) for source in inputs):
        raise ValueError("Input and output must be different files.")
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}. Choose a new --output path.")
    return path


def write_new_csv(frame, output, *inputs):
    path = new_output_path(output, *inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
    return path


def validate_titles(frame):
    if "Title" not in frame.columns:
        raise ValueError("The CSV must contain a Title column.")
    if frame["Title"].str.strip().eq("").any() or frame["Title"].duplicated().any():
        raise ValueError("Titles must be non-empty and unique before matching review decisions.")


def validate_review(frame):
    validate_titles(frame)
    if "Human_judge" not in frame.columns:
        raise ValueError("Missing Human_judge. Complete the manual review step described in README.md.")
    invalid = ~frame["Human_judge"].isin(["Relevant", "Not Relevant"])
    if invalid.any():
        raise ValueError(
            f"Complete manual review first: {int(invalid.sum())} Human_judge values are blank or invalid. "
            "Use exactly Relevant or Not Relevant."
        )