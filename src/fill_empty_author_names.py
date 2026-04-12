"""
File: fill_missing_author_names.py

Purpose
-------
This script fills missing values in the "Author full names" column of a processed
CSV file by pulling the corresponding values from an original merged CSV file.
Rows are matched based on the "Title" column.

Only rows where "Author full names" is missing or empty in the processed file
are updated. Existing non-empty values are preserved.

Input files (from data/output/):
    - merged-2026-03-28_processed.csv
    - merged-2026-03-28.csv

Output file (saved to data/output/):
    - merged-2026-03-28_processed_filled.csv

Folder structure (consistent with merge_files.py):
project_root/
│
├── data/
│   ├── input/
│   └── output/
└── src/
    └── fill_missing_author_names.py
"""

import pandas as pd
import os

# Base data folder (sibling to src/)
BASE_DATA_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

OUTPUT_FOLDER = os.path.join(BASE_DATA_FOLDER, "output")

def fill_missing_author_names(
    processed_file: str,
    original_file: str,
    output_file: str
) -> None:
    """
    Fill missing 'Author full names' in a processed CSV file using values
    from an original CSV file, matching rows by 'Title'.

    Parameters
    ----------
    processed_file : str
        Path to the processed CSV file where some author names are missing.
    original_file : str
        Path to the original CSV file containing more complete author data.
    output_file : str
        Path where the corrected CSV file will be saved.

    Returns
    -------
    None
        Writes the updated DataFrame to disk.
    """

    # Load both CSV files
    df_processed = pd.read_csv(processed_file)
    df_original = pd.read_csv(original_file)

    # Keep only relevant columns from the original file
    df_original_subset = df_original[["Title", "Author full names"]]

    # Merge the two DataFrames on Title
    df_merged = df_processed.merge(
        df_original_subset,
        on="Title",
        how="left",
        suffixes=("", "_orig")
    )

    # Identify rows where 'Author full names' is missing or empty
    missing_author_mask = (
        df_merged["Author full names"].isna() |
        (df_merged["Author full names"].astype(str).str.strip() == "")
    )

    # Fill missing values using author names from the original file
    df_merged.loc[missing_author_mask, "Author full names"] = (
        df_merged.loc[missing_author_mask, "Author full names_orig"]
    )

    # Remove the temporary column added during the merge
    df_merged.drop(columns=["Author full names_orig"], inplace=True)

    # Save the cleaned DataFrame
    df_merged.to_csv(output_file, index=False)


if __name__ == "__main__":

    # File paths (consistent with merge_files.py)
    processed_csv = os.path.join(OUTPUT_FOLDER, "merged-2026-03-28_processed.csv")
    original_csv = os.path.join(OUTPUT_FOLDER, "merged-2026-03-28.csv")
    output_csv = os.path.join(OUTPUT_FOLDER, "merged-2026-03-28_processed_filled.csv")

    # Run the data repair process
    fill_missing_author_names(
        processed_file=processed_csv,
        original_file=original_csv,
        output_file=output_csv
    )

    print("✅ Missing author names have been filled successfully.")
