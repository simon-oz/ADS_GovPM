"""Compare the three model decisions, their majority vote and the final human label."""

import re
from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data/output"
MODEL_COLUMNS = ["Relevance_phi-4-15b", "Relevance_qwen2.5-14b-it", "Relevance_qwen3-30b-a3b-it"]
VOTE = "mj_vote"
HUMAN = "Human_judge"
DECISIONS = [*MODEL_COLUMNS, VOTE, HUMAN]
SOURCES = {"A": "arXiv", "S": "Scopus", "W": "WoS"}
LABELS = {"relevant": "Relevant", "not relevant": "Not Relevant"}


def normalize_relevance(value):
    """Accept a plain label or a single explicit decision, ignoring the explanation."""
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in LABELS:
        return LABELS[text]
    if "<think>" in text:
        return None
    decisions = re.findall(r"(?m)^[ \t]*relevance:[ \t]*(.*)$", text)
    if len(decisions) != 1:
        return None
    match = re.fullmatch(r"((?:not )?relevant)[.!]?", decisions[0].strip())
    return LABELS[match.group(1)] if match else None


def majority_vote(labels):
    """Require three valid model labels. The human decision never enters the vote."""
    if len(labels) != 3 or any(pd.isna(label) or label not in LABELS.values() for label in labels):
        return None
    return "Relevant" if sum(label == "Relevant" for label in labels) >= 2 else "Not Relevant"


def prepare_decisions(records):
    """Keep the input intact and retain source and year for subgroup analysis."""
    required = {"Title", *MODEL_COLUMNS, HUMAN}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Missing columns in the reviewed CSV: {sorted(missing)}")
    df = records.copy()
    for column in [*MODEL_COLUMNS, HUMAN]:
        df[column] = records[column].map(normalize_relevance)
    df[VOTE] = [majority_vote(row) for row in df[MODEL_COLUMNS].itertuples(index=False, name=None)]
    return df


def calculate_cohens_kappa(label1, label2):
    """Return kappa, raw agreement and the number of paired valid labels."""
    pairs = [(a, b) for a, b in zip(label1, label2, strict=True) if pd.notna(a) and pd.notna(b)]
    n = len(pairs)
    if not n:
        return np.nan, np.nan, 0
    agreement = sum(a == b for a, b in pairs) / n
    left, right = zip(*pairs)
    if n < 2 or len(set(left) | set(right)) == 1:
        return np.nan, agreement, n
    return cohen_kappa_score(left, right), agreement, n


def interpret_kappa(kappa):
    """Interpret Cohen's kappa score based on standard qualitative thresholds.
    
    Args:
        kappa (float): The calculated Cohen's kappa score.
        
    Returns:
        str: A string describing the level of agreement.
    """
    if np.isnan(kappa):
        return "N/A"
    elif kappa < 0:
        return "Poor"
    elif kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost Perfect"


def parse_year(value):
    """Parse a 4-digit year from a date value.
    
    Args:
        value (str, int, or float): The raw date string or numeric value.
        
    Returns:
        int or None: The extracted 4-digit year as an integer, or None if no match.
    """
    if pd.isna(value):
        return None
    value_str = str(value).strip()
    match = re.search(r'(?:19|20)\d{2}', value_str)
    if match:
        return int(match.group())
    return None


def filter_by_year(df, min_year, date_col):
    """Filter dataframe by a minimum year threshold.
    
    Args:
        df (pd.DataFrame): The input dataframe.
        min_year (int): The minimum acceptable year (inclusive).
        date_col (str): The name of the column containing date information.
        
    Returns:
        tuple: (Filtered dataframe (pd.DataFrame), Count of valid parsed years (int)).
    """
    df_copy = df.copy()
    # Extract years into a temporary column for filtering
    df_copy['_parsed_year'] = df_copy[date_col].apply(parse_year)
    valid_years = df_copy['_parsed_year'].notna().sum()
    
    # Filter rows meeting the year criteria and clean up the temporary column
    df_filtered = df_copy[df_copy['_parsed_year'] >= min_year].copy()
    df_filtered = df_filtered.drop(columns=['_parsed_year'])
    return df_filtered, valid_years


def calculate_overall_kappa(df, columns):
    """Calculate pairwise kappa for all combinations of the provided columns.
    
    Args:
        df (pd.DataFrame): The dataset containing the labels.
        columns (list): A list of column names to analyze.
        
    Returns:
        list of dict: A list of dictionaries, each containing metrics for a pair of columns.
    """
    results = []
    for col1, col2 in combinations(columns, 2):
        kappa, agreement_rate, n_pairs = calculate_cohens_kappa(df[col1], df[col2])
        results.append({
            "column1": col1,
            "column2": col2,
            "kappa": kappa,
            "agreement": agreement_rate,
            "n_pairs": n_pairs
        })
    return results


def short_name(column):
    if column == HUMAN:
        return "Human"
    return column.removeprefix("Relevance_").removesuffix("-it")


def format_kappa(value):
    return "N/A" if np.isnan(value) else f"{value:.4f}"


def write_results(f, df, dataset_name):
    """Write the same ten comparisons overall and for each overlapping source."""
    f.write("=" * 70 + "\n")
    f.write(f"{dataset_name} (n={len(df)})\n")
    f.write("=" * 70 + "\n\n")
    f.write("Overall Pairwise Cohen's Kappa\n")
    f.write("-" * 70 + "\n")
    results = calculate_overall_kappa(df, DECISIONS)
    for r in sorted(results, key=lambda r: np.nan_to_num(r["kappa"], nan=-np.inf), reverse=True):
        pair = f"{short_name(r['column1'])} vs {short_name(r['column2'])}"
        kappa = format_kappa(r["kappa"])
        if kappa != "N/A":
            kappa += f" ({interpret_kappa(r['kappa'])})"
        agreement = f"{r['agreement']:.2%}" if r["n_pairs"] else "N/A"
        f.write(f"{pair}: Kappa={kappa}, Agreement={agreement}, n={r['n_pairs']}\n")

    f.write("\nCounts against the final human decision (positive = Relevant)\n")
    f.write(f"{'Decision':<18} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'n':>5}\n")
    for column in [*MODEL_COLUMNS, VOTE]:
        paired = df[[HUMAN, column]].dropna()
        if paired.empty:
            tn = fp = fn = tp = 0
        else:
            tn, fp, fn, tp = confusion_matrix(
                paired[HUMAN], paired[column], labels=["Not Relevant", "Relevant"]
            ).ravel()
        f.write(f"{short_name(column):<18} {tp:5} {fp:5} {fn:5} {tn:5} {len(paired):5}\n")
    f.write("\n")

    if "Source" in df:
        f.write("Cohen's Kappa by Source (valid pairs in parentheses)\n")
        f.write(f"{'Comparison':<34}" + "".join(f"{s:>15}" for s in SOURCES.values()) + "\n")
        source = df["Source"].str.upper()
        groups = [df[source.str.contains(key, na=False)] for key in SOURCES]
        for a, b in combinations(DECISIONS, 2):
            pair = f"{short_name(a)} vs {short_name(b)}"
            cells = []
            for group in groups:
                kappa, _, n = calculate_cohens_kappa(group[a], group[b])
                cells.append(f"{format_kappa(kappa)} ({n})")
            f.write(f"{pair:<34}" + "".join(f"{cell:>15}" for cell in cells) + "\n")
        f.write("\n")


def build_report(df):
    """Use a single report for the terminal and the saved results."""
    f = StringIO()
    f.write("Cohen's Kappa Analysis Results\n\n")
    f.write("Columns Analyzed:\n")
    for column in DECISIONS:
        f.write(f"  - {column} (missing or invalid: {df[column].isna().sum()})\n")
    f.write("\nmj_vote is a retrospective two-of-three vote requiring all three model labels.\n")
    f.write("Each model contributes to the vote. Human_judge is excluded from the vote and unchanged.\n")
    f.write("Each comparison uses paired valid decisions. N/A denotes an undefined result.\n")
    f.write("TP = true positives, FP = false positives, FN = false negatives, TN = true negatives.\n")
    if "Source" in df:
        f.write("Sources overlap. A = arXiv, S = Scopus, W = Web of Science.\n")
    f.write("\n")
    write_results(f, df, "Whole Dataset")
    year_columns = ["Year", "Publication Year", "Published", "Date", "year"]
    year_col = next((c for c in year_columns if c in df), None)
    if year_col:
        recent, _ = filter_by_year(df, 2024, year_col)
        if not recent.empty:
            write_results(f, recent, "Post-2023 Dataset (Year > 2023)")

    f.write("Interpretation Guide\n")
    f.write("  k < 0: Poor\n")
    f.write("  0.00 <= k < 0.20: Slight\n")
    f.write("  0.20 <= k < 0.40: Fair\n")
    f.write("  0.40 <= k < 0.60: Moderate\n")
    f.write("  0.60 <= k < 0.80: Substantial\n")
    f.write("  0.80 <= k <= 1.00: Almost Perfect\n")
    return f.getvalue()


def main():
    input_file = OUTPUT_DIR / "merged-2026-03-28_processed_filled_RJ.csv"
    report_file = OUTPUT_DIR / "cohens_kappa_results_comprehensive.txt"
    decisions_file = OUTPUT_DIR / "relevance_decisions_with_mj_vote.csv"
    records = pd.read_csv(input_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if records.empty:
        raise ValueError(f"No records in {input_file}")
    df = prepare_decisions(records)
    report = build_report(df)
    df[["Title", *DECISIONS]].to_csv(decisions_file, index=False, encoding="utf-8")
    report_file.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\nSaved: {decisions_file}\nReport: {report_file}")


if __name__ == "__main__":
    main()
