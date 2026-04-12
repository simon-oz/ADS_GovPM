"""
Script to calculate Cohen's Kappa among Relevance columns, with breakdown by source.

This script calculates Cohen's kappa coefficient between pairs of columns:
- Relevance_phi-4-15b
- Relevance_qwen2.5-14b-it
- Relevance_qwen3-30b-a3b-it
- Human_judge

It performs analysis on:
1. Whole dataset (no filter)
2. Dataset filtered by year > 2023

For each dataset, it calculates:
- Overall pairwise Cohen's Kappa
- Source breakdown (Human vs each model for Arxiv, Scopus, WoS)

Source definitions:
- Arxiv: Source contains 'A' (A, AS, AW, ASW)
- Scopus: Source contains 'S' (S, AS, SW, ASW)
- WoS: Source contains 'W' (W, AW, SW, ASW)

Functions included in this file:
- normalize_relevance: Standardizes string relevance values for comparison.
- calculate_cohens_kappa: Computes the kappa score and agreement metrics between two sets of labels.
- interpret_kappa: Maps a numerical kappa score to a qualitative category.
- parse_year: Extracts a 4-digit year from a given date string.
- filter_by_year: Filters a dataframe to only include rows from a specified year onwards.
- calculate_overall_kappa: Computes pairwise kappa combinations across all specified columns.
- calculate_source_kappa: Computes kappa between human and models, grouped by academic source.
- format_kappa_table: Restructures grouped results into a nested dictionary for tabular output.
- write_results: Writes all analysis outputs and tables into a formatted text file.
- main: Orchestrates the data loading, preprocessing, analysis, and exporting.
"""

import pandas as pd
from itertools import combinations
from sklearn.metrics import cohen_kappa_score
import numpy as np


def normalize_relevance(value):
    """Normalize relevance values to 'Relevant' or 'Not Relevant'.
    
    Args:
        value (str or float): The raw relevance string or NaN from the dataframe.
        
    Returns:
        str or None: 'Relevant', 'Not Relevant', or None if invalid/missing.
    """
    # Handle missing values directly
    if pd.isna(value):
        return None
    value_str = str(value).strip()
    
    # Check for keywords to normalize the labels
    if "not relevant" in value_str.lower():
        return "Not Relevant"
    elif "relevant" in value_str.lower():
        return "Relevant"
    return None


def calculate_cohens_kappa(label1, label2):
    """Calculate Cohen's kappa between two label arrays.
    
    Args:
        label1 (list or pd.Series): The first array of classification labels.
        label2 (list or pd.Series): The second array of classification labels.
        
    Returns:
        tuple: (kappa score (float), agreement rate (float), number of valid pairs (int)).
               Returns np.nan for kappa if calculation fails or pairs are insufficient.
    """
    # Filter out any pairs where one or both labels are None
    valid_pairs = [(l1, l2) for l1, l2 in zip(label1, label2) if l1 is not None and l2 is not None]
    
    # Cohen's Kappa requires at least two valid pairs to calculate
    if len(valid_pairs) < 2:
        return np.nan, 0, 0
        
    labels1, labels2 = zip(*valid_pairs)
    
    # Calculate simple percentage agreement
    agreement_count = sum(1 for l1, l2 in valid_pairs if l1 == l2)
    agreement_rate = agreement_count / len(valid_pairs)
    
    try:
        kappa = cohen_kappa_score(labels1, labels2)
        return kappa, agreement_rate, len(valid_pairs)
    except Exception as e:
        # Fallback in case of sklearn calculation errors (e.g., singular classes)
        return np.nan, agreement_rate, len(valid_pairs)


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
    import re
    # Look for any 4 digits starting with '20' (e.g., 2023, 2024)
    match = re.search(r'(20\d{2})', value_str)
    if match:
        return int(match.group(1))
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
    # Ensure we only attempt combinations on columns that actually exist in the dataframe
    col_names = [col for col in columns if col in df.columns]
    
    # Generate all unique pairs of columns
    for col1, col2 in combinations(col_names, 2):
        labels1 = df[col1].apply(normalize_relevance).tolist()
        labels2 = df[col2].apply(normalize_relevance).tolist()
        
        kappa, agreement_rate, n_pairs = calculate_cohens_kappa(labels1, labels2)
        results.append({
            "column1": col1,
            "column2": col2,
            "kappa": kappa,
            "agreement": agreement_rate,
            "n_pairs": n_pairs
        })
    return results


def calculate_source_kappa(df, relevance_columns, human_col):
    """Calculate Human vs each model kappa, broken down by data source.
    
    Args:
        df (pd.DataFrame): The dataset containing source and label data.
        relevance_columns (list): List of column names representing model outputs.
        human_col (str): The column name representing the human ground truth.
        
    Returns:
        list of dict: A list of dictionaries containing kappa metrics grouped by source and model.
    """
    results = []
    # Mapping source identifiers to full names and descriptions
    source_info = {
        'A': {'name': 'Arxiv', 'description': 'Source contains A (A, AS, AW, ASW)'},
        'S': {'name': 'Scopus', 'description': 'Source contains S (S, AS, SW, ASW)'},
        'W': {'name': 'WoS', 'description': 'Source contains W (W, AW, SW, ASW)'}
    }

    for source_key, source_meta in source_info.items():
        # Filter dataframe for the specific source letter
        df_source = df[df['Source'].astype(str).str.upper().str.contains(source_key, na=False)]
        if len(df_source) == 0:
            continue

        # Compare human labels against each model's labels for this source subset
        for model_col in relevance_columns:
            if model_col not in df.columns or human_col not in df.columns:
                continue
            labels_human = df_source[human_col].apply(normalize_relevance).tolist()
            labels_model = df_source[model_col].apply(normalize_relevance).tolist()
            
            kappa, agreement_rate, n_pairs = calculate_cohens_kappa(labels_human, labels_model)
            results.append({
                "source": source_meta['name'],
                # Strip prefix/suffix to make the model name cleaner for output
                "model": model_col.replace("Relevance_", "").replace("-it", ""),
                "kappa": kappa,
                "agreement": agreement_rate,
                "n_pairs": n_pairs
            })
    return results


def format_kappa_table(results):
    """Format source results into a nested dictionary for easier summary table generation.
    
    Args:
        results (list of dict): The raw results from calculate_source_kappa.
        
    Returns:
        dict: Nested dictionary structured as {Source: {Model: Kappa}}.
    """
    table = {}
    for r in results:
        source = r['source']
        if source not in table:
            table[source] = {}
        table[source][r['model']] = r['kappa']
    return table


def write_results(f, overall_results, source_results, dataset_name, n_rows):
    """Write formatted analysis results to an opened file object."""
    f.write("=" * 70 + "\n")
    f.write(f"{dataset_name} (n={n_rows})\n")
    f.write("=" * 70 + "\n\n")

    # Overall pairwise kappa section
    f.write("-" * 70 + "\n")
    f.write("Overall Pairwise Cohen's Kappa\n")
    f.write("-" * 70 + "\n\n")

    if overall_results:
        sorted_results = sorted(overall_results, key=lambda x: x['kappa'] if not np.isnan(x['kappa']) else -1, reverse=True)
        for r in sorted_results:
            short1 = r['column1'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column1'] else "Human"
            short2 = r['column2'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column2'] else "Human"
            f.write(f"{short1} vs {short2}: Kappa={r['kappa']:.4f} ({interpret_kappa(r['kappa'])}), Agreement={r['agreement']:.2%}\n")
    f.write("\n")

    # Source breakdown section
    if source_results:
        f.write("-" * 70 + "\n")
        f.write("Cohen's Kappa by Source (Human vs Models)\n")
        f.write("-" * 70 + "\n\n")

        table = format_kappa_table(source_results)
        f.write(f"{'Source':<10} {'phi-4-15b':<12} {'qwen2.5-14b':<12} {'qwen3-30b':<12} {'N':<6}\n")
        f.write("-" * 52 + "\n")

        for source_name in ['Arxiv', 'Scopus', 'WoS']:
            if source_name in table:
                # FIX: Look up the exact cleaned string keys that were saved in the dictionary
                phi = table[source_name].get('phi-4-15b', np.nan)
                qwen = table[source_name].get('qwen2.5-14b', np.nan) 
                qwen3 = table[source_name].get('qwen3-30b-a3b', np.nan) 
                
                # FIX: Extract the actual 'n_pairs' integer from the results list instead of counting items
                n = next((r['n_pairs'] for r in source_results if r['source'] == source_name and r['model'] == 'phi-4-15b'), 0)

                phi_str = f"{phi:.4f}" if not np.isnan(phi) else "N/A"
                qwen_str = f"{qwen:.4f}" if not np.isnan(qwen) else "N/A"
                qwen3_str = f"{qwen3:.4f}" if not np.isnan(qwen3) else "N/A"

                f.write(f"{source_name:<10} {phi_str:<12} {qwen_str:<12} {qwen3_str:<12} {n:<6}\n")
            else:
                f.write(f"{source_name:<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'0':<6}\n")
        f.write("\n")

    

def main():
    """Main execution block: loads data, runs required analyses, and writes output files."""
    input_file = "data/output/merged-2026-03-28_processed_filled_RJ.csv"
    output_file = "data/output/cohens_kappa_results_comprehensive.txt"

    print("=" * 70)
    print("Cohen's Kappa Calculation (Comprehensive Analysis)")
    print("=" * 70)

    # Load data
    print(f"\nLoading data from: {input_file}")
    try:
        df = pd.read_csv(input_file)
    except:
        # Fallback to tab separator if CSV format fails
        df = pd.read_csv(input_file, sep='\t')

    print(f"Loaded {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")

    # Find year column
    year_col = None
    # Support various standard date/year column names
    for col in ['Year', 'Publication Year', 'Published', 'Date', 'year']:
        if col in df.columns:
            year_col = col
            break

    if year_col:
        print(f"\nYear column found: {year_col}")
    else:
        print("\nYear column not found")

    # Find source column
    has_source = 'Source' in df.columns
    if has_source:
        print(f"Source column found. Unique values: {df['Source'].unique()}")
    else:
        print("Source column not found")

    # Define columns
    relevance_columns = ["Relevance_phi-4-15b", "Relevance_qwen2.5-14b-it", "Relevance_qwen3-30b-a3b-it"]
    human_col = "Human_judge"

    # ========================================
    # ANALYSIS 1: Whole Dataset (No Filter)
    # ========================================
    print("\n" + "=" * 70)
    print("ANALYSIS 1: Whole Dataset")
    print("=" * 70)

    df_whole = df.copy()
    print(f"Rows: {len(df_whole)}")

    # Calculate overall correlations and source correlations
    overall_whole = calculate_overall_kappa(df_whole, relevance_columns + [human_col])
    source_whole = calculate_source_kappa(df_whole, relevance_columns, human_col) if has_source else []

    print("\nOverall Kappa:")
    for r in overall_whole:
        short1 = r['column1'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column1'] else "Human"
        short2 = r['column2'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column2'] else "Human"
        print(f"  {short1} vs {short2}: {r['kappa']:.4f}")

    if source_whole:
        print("\nSource Breakdown (Human vs Models):")
        table = format_kappa_table(source_whole)
        for source in ['Arxiv', 'Scopus', 'WoS']:
            if source in table:
                phi = table[source].get('phi-4-15b', np.nan)
                qwen = table[source].get('qwen2.5-14b-it', np.nan)
                qwen3 = table[source].get('qwen3-30b-a3b-it', np.nan)
                
                phi_str   = f"{phi:.4f}"   if not np.isnan(phi)   else "N/A"
                qwen_str  = f"{qwen:.4f}"  if not np.isnan(qwen)  else "N/A"
                qwen3_str = f"{qwen3:.4f}" if not np.isnan(qwen3) else "N/A"

                print(f"  {source}: phi={phi_str}, qwen={qwen_str}, qwen3={qwen3_str}")


    # ========================================
    # ANALYSIS 2: Post-2023 Dataset
    # ========================================
    overall_post2023 = []
    source_post2023 = []

    if year_col:
        print("\n" + "=" * 70)
        print("ANALYSIS 2: Post-2023 Dataset")
        print("=" * 70)

        # Filter strictly for papers from 2024 and onwards
        df_post2023, valid_years = filter_by_year(df, 2024, year_col)
        print(f"Rows: {len(df_post2023)} (filtered from {len(df)} with {valid_years} valid years)")

        if len(df_post2023) > 0:
            overall_post2023 = calculate_overall_kappa(df_post2023, relevance_columns + [human_col])
            source_post2023 = calculate_source_kappa(df_post2023, relevance_columns, human_col) if has_source else []

            print("\nOverall Kappa:")
            for r in overall_post2023:
                short1 = r['column1'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column1'] else "Human"
                short2 = r['column2'].replace("Relevance_", "").replace("-it", "") if "Relevance" in r['column2'] else "Human"
                print(f"  {short1} vs {short2}: {r['kappa']:.4f}")

            if source_post2023:
                print("\nSource Breakdown (Human vs Models):")
                table = format_kappa_table(source_post2023)
                for source in ['Arxiv', 'Scopus', 'WoS']:
                    if source in table:
                        phi = table[source].get('phi-4-15b', np.nan)
                        qwen = table[source].get('qwen2.5-14b-it', np.nan)
                        qwen3 = table[source].get('qwen3-30b-a3b-it', np.nan)
                        phi_str   = f"{phi:.4f}"   if not np.isnan(phi)   else "N/A"
                        qwen_str  = f"{qwen:.4f}"  if not np.isnan(qwen)  else "N/A"
                        qwen3_str = f"{qwen3:.4f}" if not np.isnan(qwen3) else "N/A"

                        print(f"  {source}: phi={phi_str}, qwen={qwen_str}, qwen3={qwen3_str}")

    else:
        print("\nNo year column - skipping post-2023 analysis")

    # ========================================
    # WRITE RESULTS TO FILE
    # ========================================
    print("\n" + "=" * 70)
    print("Writing results to file...")
    print("=" * 70)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Cohen's Kappa Analysis Results\n")
        f.write("Comprehensive Analysis: Whole Dataset & Post-2023 Dataset\n")
        f.write("=" * 70 + "\n\n")

        f.write("Columns Analyzed:\n")
        for col in relevance_columns + [human_col]:
            f.write(f"  - {col}\n")
        f.write("\n")

        if has_source:
            f.write("Source Definitions:\n")
            f.write("  - Arxiv: Source contains 'A' (A, AS, AW, ASW)\n")
            f.write("  - Scopus: Source contains 'S' (S, AS, SW, ASW)\n")
            f.write("  - WoS: Source contains 'W' (W, AW, SW, ASW)\n\n")

        # Write results for the Whole dataset
        write_results(f, overall_whole, source_whole, "Whole Dataset", len(df_whole))

        # Write results for Post-2023 dataset if the calculations were successful
        if overall_post2023 or source_post2023:
            write_results(f, overall_post2023, source_post2023, "Post-2023 Dataset (Year > 2023)", len(df_post2023))

        # Append qualitative interpretation guide at the very end
        f.write("=" * 70 + "\n")
        f.write("Interpretation Guide\n")
        f.write("=" * 70 + "\n")
        f.write("  < 0.00: Poor\n")
        f.write("  0.00 - 0.20: Slight\n")
        f.write("  0.21 - 0.40: Fair\n")
        f.write("  0.41 - 0.60: Moderate\n")
        f.write("  0.61 - 0.80: Substantial\n")
        f.write("  0.81 - 1.00: Almost Perfect\n")

    print(f"\n✅ Results saved to: {output_file}")


if __name__ == "__main__":
    main()