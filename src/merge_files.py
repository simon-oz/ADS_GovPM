"""
This script loads bibliographic data exported from Scopus, Web of Science (WoS),
and arXiv, normalizes their schemas, cleans and standardizes titles, removes
duplicates, merges all records into a unified dataset, and outputs a combined
CSV file. It also prints summary statistics about the merge process.

Main steps:
1. Load CSV files from the data/input directory.
2. Normalize column names and align schemas across sources.
3. Clean and normalize titles for deduplication.
4. Deduplicate entries within each source using a scoring heuristic.
5. Merge all sources, preferring Scopus > WoS > arXiv when duplicates exist.
6. Output the merged dataset to data/output and print summary statistics.
"""

import pandas as pd
from collections import Counter
import os
import re
import unicodedata
from typing import Any, Dict, List


# -----------------------------
# Config
# -----------------------------
# Base data folder (sibling to src/)
BASE_DATA_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

# Input and output folders
INPUT_FOLDER = os.path.join(BASE_DATA_FOLDER, "input")
OUTPUT_FOLDER = os.path.join(BASE_DATA_FOLDER, "output")

# Input CSV files
SCOPUS_FILE = os.path.join(INPUT_FOLDER, "scopus-2026-03-28.csv")
WOS_FILE = os.path.join(INPUT_FOLDER, "wos-2026-03-28.csv")
ARXIV_FILE = os.path.join(INPUT_FOLDER, "arxiv-2026-03-28.csv")

# Output CSV file
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "merged-2026-03-28.csv")

TARGET_COLUMNS: List[str] = [
    "Author full names", "Title", "Year", "Publication Date",
    "Source title", "Affiliations", "Abstract",
    "Author Keywords", "Index Keywords",
    "Language", "Document Type"
]


# -----------------------------
# Helpers
# -----------------------------
def normalize_title(title: Any) -> str:
    """Normalize a title string for deduplication."""
    if pd.isna(title):
        return ""

    text = str(title).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text


def clean_cell(value: Any) -> str:
    """Clean a cell value by removing newlines and trimming whitespace."""
    if pd.isna(value):
        return ""
    return str(value).replace("\n", " ").replace("\r", " ").strip()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from all column names."""
    df.columns = [c.strip() for c in df.columns]
    return df


def safe_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Safely extract a column or return a blank fallback column."""
    return df[col] if col in df.columns else pd.Series([""] * len(df))


# -----------------------------
# Schema Alignment
# -----------------------------
def align_scopus(df: pd.DataFrame) -> pd.DataFrame:
    """Align Scopus dataframe to the unified schema."""
    return df


def align_wos(df: pd.DataFrame) -> pd.DataFrame:
    """Align Web of Science dataframe to the unified schema."""
    return pd.DataFrame({
        "Author full names": safe_col(df, "Author Full Names"),
        "Title": safe_col(df, "Title"),
        "Year": safe_col(df, "Year"),
        "Publication Date": safe_col(df, "Publication Date"),
        "Source title": safe_col(df, "Source Title"),
        "Affiliations": safe_col(df, "Affiliations"),
        "Abstract": safe_col(df, "Abstract"),
        "Author Keywords": safe_col(df, "Author Keywords"),
        "Index Keywords": safe_col(df, "Index Keywords"),
        "Language": safe_col(df, "Language"),
        "Document Type": safe_col(df, "Document Type")
    })


def align_arxiv(df: pd.DataFrame) -> pd.DataFrame:
    """Align arXiv dataframe to the unified schema."""
    n = len(df)
    return pd.DataFrame({
        "Author full names": safe_col(df, "Author Full Names"),
        "Title": safe_col(df, "Title"),
        "Year": safe_col(df, "Year"),
        "Publication Date": safe_col(df, "Publication Date"),
        "Source title": pd.Series(["arXiv"] * n),
        "Affiliations": pd.Series([""] * n),
        "Abstract": safe_col(df, "Abstract"),
        "Author Keywords": safe_col(df, "Subjects"),
        "Index Keywords": pd.Series([""] * n),
        "Language": pd.Series(["English"] * n),
        "Document Type": pd.Series(["Preprint"] * n)
    })


# -----------------------------
# Deduplication
# -----------------------------
def compute_score(df: pd.DataFrame) -> pd.Series:
    """Compute a heuristic score for each row to determine which duplicate to keep."""
    score = df.notna().sum(axis=1)
    score += (df["Abstract"] != "").astype(int) * 5
    score += (df["Author Keywords"] != "").astype(int) * 3
    return score


def deduplicate(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Deduplicate entries within a single source based on normalized titles."""
    print(f"\n--- Deduplicating {name} ---")

    before = len(df)
    dup_counts = df["norm_title"].value_counts()
    print(f"{name}: {(dup_counts > 1).sum()} duplicated titles")

    df["score"] = compute_score(df)
    df = df.sort_values("score", ascending=False)
    df = df.drop_duplicates(subset=["norm_title"], keep="first")

    after = len(df)
    print(f"{name}: removed {before - after} duplicates")

    return df.drop(columns=["score"])


# -----------------------------
# Load
# -----------------------------
print("Loading data...")

scopus = normalize_columns(pd.read_csv(SCOPUS_FILE, dtype=str))
wos = normalize_columns(pd.read_csv(WOS_FILE, dtype=str))
arxiv = normalize_columns(pd.read_csv(ARXIV_FILE, dtype=str))


# -----------------------------
# Align
# -----------------------------
scopus = align_scopus(scopus)
wos = align_wos(wos)
arxiv = align_arxiv(arxiv)


# -----------------------------
# Normalize titles
# -----------------------------
for df in [scopus, wos, arxiv]:
    df["norm_title"] = df["Title"].apply(normalize_title)
    df.drop(df[df["norm_title"] == ""].index, inplace=True)


# -----------------------------
# Deduplicate
# -----------------------------
scopus = deduplicate(scopus, "Scopus")
wos = deduplicate(wos, "WoS")
arxiv = deduplicate(arxiv, "Arxiv")


# -----------------------------
# Dict conversion
# -----------------------------
scopus_dict: Dict[str, Dict[str, Any]] = scopus.set_index("norm_title").to_dict("index")
wos_dict: Dict[str, Dict[str, Any]] = wos.set_index("norm_title").to_dict("index")
arxiv_dict: Dict[str, Dict[str, Any]] = arxiv.set_index("norm_title").to_dict("index")


# -----------------------------
# Merge
# -----------------------------
print("\nMerging datasets...")

all_titles = set(scopus_dict) | set(wos_dict) | set(arxiv_dict)

merged_rows: List[Dict[str, str]] = []
source_counter = Counter()

for title in all_titles:
    in_s = title in scopus_dict
    in_w = title in wos_dict
    in_a = title in arxiv_dict

    source = ""
    if in_a: source += "A"
    if in_s: source += "S"
    if in_w: source += "W"

    source_counter[source] += 1

    if in_s:
        row = scopus_dict[title]
    elif in_w:
        row = wos_dict[title]
    else:
        row = arxiv_dict[title]

    new_row = {col: clean_cell(row.get(col, "")) for col in TARGET_COLUMNS}
    new_row["Source"] = source

    merged_rows.append(new_row)


# -----------------------------
# Output
# -----------------------------
merged_df = pd.DataFrame(merged_rows)
merged_df = merged_df[TARGET_COLUMNS + ["Source"]]

# Ensure output folder exists
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

merged_df.to_csv(OUTPUT_FILE, index=False)


# -----------------------------
# Stats
# -----------------------------
print("\n===== Merge Statistics =====")
print(f"Total unique papers: {len(all_titles)}")
print(f"Total merged rows: {len(merged_df)}\n")

for k in ["ASW", "AS", "SW", "AW", "A", "S", "W"]:
    print(f"{k}: {source_counter[k]}")

print("\nOutput:", OUTPUT_FILE)
