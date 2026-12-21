# ADS_GovPM | 28 March 2026

## Project Structure

This project is organized into source scripts and data directories to facilitate a reproducible workflow for bibliographic data collection, merging, LLM-based relevance judging, and thematic analysis.

```text
ADS_GovPM/
├── README.md                                 # Project documentation and step-by-step workflow guide
├── requirements.txt                          # Python dependencies required to run the project (Python 3.12+)
├── src/                                      # Source code directory containing all processing scripts
│   ├── search_arxiv.py                       # Searches arXiv and exports results to a dated CSV file
│   ├── merge_files.py                        # Merges arXiv, Scopus, and Web of Science exports, deduplicating by normalized title
│   ├── relevant_judge_llms_clean.py          # Runs local LLMs (Qwen3, Qwen2.5, Phi-4) to generate relevance judgments for merged papers
│   ├── fill_empty_author_names.py            # Populates missing author names in the relevance judgment CSV using the merged dataset
│   ├── calculate_cohens_kappa_by_source_year.py # Calculates Cohen’s κ agreement between model judgments and human decisions
│   └── paper_theme_assign.py                 # Assigns thematic keywords to papers and generates classification statistics
├── data/                                     # Data directory for inputs and outputs
│   ├── input/                                # Raw input datasets and curated paper lists
│   │   ├── arxiv-2026-03-28.csv              # Raw arXiv search export (123 records)
│   │   ├── scopus-2026-03-28.csv             # Raw Scopus search export (128 records)
│   │   ├── wos-2026-03-28.csv                # Raw Web of Science search export (50 records)
│   │   ├── paper_list-2026-03-28.csv         # Intermediate paper list
│   │   └── paper_list-2026-03-28_labelled.csv # Final curated and labelled paper list (162 references)
│   └── output/                               # Generated outputs from the processing pipeline
│       ├── merged-2026-03-28.csv             # Deduplicated and merged dataset (242 records)
│       ├── merged-2026-03-28_RJ.csv          # Merged dataset with LLM relevance judgment columns
│       ├── merged-2026-03-28_processed_filled_RJ.csv # Reviewed records for agreement analysis (88 relevant, 152 non-relevant)
│       ├── cohens_kappa_results_comprehensive.txt # Text file containing Cohen’s κ agreement results
│       ├── classified_papers.csv             # Theme assignments and candidate flags
│       └── classified_papers_summary.txt     # Paper totals and counts for each theme
```

## 1. Collect the three bibliographic datasets

Run the commands from the project root with Python 3.12 and the packages in [requirements.txt](requirements.txt).

**To reproduce the saved March results**, run Steps 7 and 9 directly. They use the supplied human-reviewed CSV and labelled paper list, respectively. No model downloads or new judgements are needed.

**To repeat the full workflow**, start in a separate copy with only the three CSV files below in `data/input/` and an empty `data/output/` directory. Steps 5, 6 and 8 require human decisions and manual selection.

The command `python src/search_arxiv.py` generates an arXiv CSV dated on the day of the search. Use the saved 28 March export for this analysis, since a new search may return different papers.

| Input file | Source | Records |
| --- | --- | ---: |
| [arxiv-2026-03-28.csv](data/input/arxiv-2026-03-28.csv) | arXiv search using [search_arxiv.py](src/search_arxiv.py) | 123 |
| [scopus-2026-03-28.csv](data/input/scopus-2026-03-28.csv) | Search results exported from Scopus | 128 |
| [wos-2026-03-28.csv](data/input/wos-2026-03-28.csv) | Search results exported from Web of Science | 50 |

## 2. Merge the search results

```bash
python src/merge_files.py
```

The script reads all three exports, standardises their author columns as `Author full names` and groups the 301 records by normalised title. For titles found in more than one source, the script prefers the Scopus record, followed by Web of Science and then arXiv.

The result is `data/output/merged-2026-03-28.csv` with **242 records** plus a header. Keep this file unchanged. Step 3 uses it for model screening and Step 4 uses it to look up author names.

## 3. Generate model relevance judgements

```bash
python src/relevant_judge_llms_clean.py
```

The script reads `data/output/merged-2026-03-28.csv` from Step 2 without any command-line arguments. Each model receives the title, the first 350 characters of the abstract and the author keywords for each paper.

The script downloads any missing models and runs them one at a time. It can use CUDA devices `0` and `1` in PCI bus order, with CPU offloading as needed. Both Qwen models allow up to 128 new tokens per paper, with thinking disabled for Qwen3. Phi-4 allows up to 4,096 tokens to finish reasoning and give its decision.

After all three models finish, the script saves `data/output/merged-2026-03-28_RJ.csv` for Step 4. It keeps all **242 records** in their original order, preserves the original fields and adds four columns.

| Column | Contents |
| --- | --- |
| `Relevance_qwen3-30b-a3b-it` | Response from `Qwen/Qwen3-30B-A3B` |
| `Relevance_qwen2.5-14b-it` | Response from `Qwen/Qwen2.5-14B-Instruct` |
| `Relevance_phi-4-15b` | Response from `microsoft/Phi-4-reasoning` |
| `Human_judge` | Leave blank until the human review in Step 5. |

Each model column holds the final response, including the reason. Check any records flagged in the terminal for a missing or ambiguous decision before calculating agreement. If a rerun changes the output, the script keeps the previous CSV alongside it with a timestamp and a `.bak` extension.

## 4. Fill missing author names

Run this step before human review. The author names come from the three original exports through the merged file created in Step 2.

```bash
python src/fill_empty_author_names.py
```

For each blank `Author full names` field in `data/output/merged-2026-03-28_RJ.csv`, the script looks up the exact `Title` in `data/output/merged-2026-03-28.csv`. If the name is still missing, it checks the corresponding original exports for an unambiguous match. It preserves existing names, row order and model responses.

Use `data/output/merged-2026-03-28_RJ_filled.csv` for Step 5 even if the script reports zero fields filled. The 10 records with blank author fields in the March collection appear only in Scopus. Their Scopus records also lack author names, so those fields remain blank.

## 5. Record the final human decisions

Open `data/output/merged-2026-03-28_RJ_filled.csv`. The March review removed two duplicate records from the 242 merged records before calculating agreement.

- For the 2022 Samarasinghe et al. paper, keep the title starting `Grammar -based` and remove the variant starting `Grammar-based`.
- Keep `Toward Teachable Autotelic Agents` (2023) and remove `Towards Teachable Autotelic Agents` (2021).

Read the model responses, title and abstract, consulting the full paper where needed. Assess whether each paper describes or evaluates agent planning, reasoning or feedback in scientific discovery. Enter `Relevant` or `Not Relevant` in `Human_judge` for every retained record. Preserve the three model response columns and both classes of human decisions.

Save this completed copy as `data/output/merged-2026-03-28_processed_filled_RJ.csv` in UTF-8 CSV format. Steps 6 and 7 read this file. The March review comprised **240 records** (88 relevant and 152 non-relevant). Fresh predictions and human judgements can differ.

## 6. Manually curate the paper list

Work from the 88 records marked `Relevant` in Step 5. Keep the full reviewed CSV unchanged for Step 7.

1. Exclude the three relevant papers published before 2022. These are the knowledge acquisition review by Leu and Abbass (2016), KDMAS by Kadar and Tulbure (2017) and the Behavior Babbling paper by Gizzi et al. (2021). This leaves 85 records.
2. For the two titles beginning with `Probabilistic phase labeling and lattice refinement` (Chang et al.), keep the 2025 journal article and omit the 2023 preprint from the paper list. Both versions remain in the agreement analysis.

Carry the **84 screened candidates** forward to Step 8.

## 7. Calculate Cohen’s κ

```bash
python src/calculate_cohens_kappa_by_source_year.py
```

The script reads all 240 records in `data/output/merged-2026-03-28_processed_filled_RJ.csv` from Step 5. Before running it on new predictions, verify that each response contains one explicit decision, either `Relevance: Relevant` or `Relevance: Not Relevant`.

The script writes `data/output/cohens_kappa_results_comprehensive.txt` with overall and source-specific agreement for the full review and the subset of 161 records published from 2024 onwards. Source groups overlap when a paper appears in multiple databases.

## 8. Prepare the labelled paper list

Manually add 59 discovery papers and 19 supporting references to the 84 screened candidates. For Boiko et al., include `Autonomous chemical research with large language models` once and omit its preprint `Emergent autonomous scientific research capabilities of large language models`.

Save the **162 references** as `data/input/paper_list-2026-03-28_labelled.csv` in UTF-8. Use one row per reference with a unique `Title`, its `Abstract` and a `Label`. The March file also includes `Publication Year` and `Author`. Use the supplied labelled CSV to reproduce the exact March selections and abstract text.

| Label | Origin | March references | Discovery candidate |
| --- | --- | ---: | --- |
| `Relevant` | Screened papers retained in Step 6 | 84 | Yes |
| `MA` | Manually added discovery papers | 59 | Yes |
| `MO` | Manually added supporting references | 19 | No |

To cross-check the final list against `data/input/paper_list-2026-03-28.csv`, compare titles after trimming spaces and check the publication years. The 167-row intermediate list contains five entries omitted from the 162-row labelled list. These exclusions are already reflected in the counts above.

| Intermediate record (excluding header) | Entry | Selection decision |
| ---: | --- | --- |
| 1 | Leu and Abbass (2016) | Excluded by the Step 6 year cutoff. |
| 80 | Boiko et al. (2023) preprint | Kept the journal article. |
| 105 | Large Language Model-Driven Knowledge Discovery for Designing Advanced Micro/Nano Electrocatalyst Materials (2025) | Marked `Not Relevant` in Step 5. |
| 128 | Autonomous Hypothesis Generation as an Environment Learning Mechanism for Agent Design (2015) | Marked `Not Relevant` in Step 5. |
| 159 | PiFlow (2026) | Kept the 2025 entry (record 116). |

## 9. Calculate theme statistics

```bash
python src/paper_theme_assign.py
```

Run this command once from the project root. The script reads `data/input/paper_list-2026-03-28_labelled.csv` from Step 8 and searches each title and abstract using seven keyword lists.

Matching is case-insensitive. Each keyword or phrase must start at a word boundary. For example, `search` matches `search` and `searching` but skips `research`. A paper counts once per matching theme, even when several keywords match the same theme.

- [classified_papers.csv](data/output/classified_papers.csv) contains one row per `Title` and `Theme` assignment. The `AllPapersWithTheme` and `CandidatesWithTheme` counts repeat for each row of the same theme. Read each count once per theme.
- [classified_papers_summary.txt](data/output/classified_papers_summary.txt) saves the terminal output for all references and discovery candidates. Papers with no matches count towards the paper totals and have no assignment rows in the CSV.

To reproduce **Table 1**, use the `Candidates` column in the summary or filter the CSV to `IsCandidate = True` (labels `Relevant` and `MA`). For the database-only comparison, filter to `Label = Relevant` and count rows by `Theme`. Divide each theme count by 143 or 84, respectively, and report percentages to one decimal place. A paper can contribute to several themes, so the percentages can sum to more than 100%.

| March results | All references | Discovery candidates | Database-derived candidates |
| --- | ---: | ---: | ---: |
| Papers | 162 | 143 | 84 |
| Papers with at least one theme | 156 | 141 | 84 |
| Papers without a theme | 6 | 2 | 0 |
| Theme assignments | 476 | 440 | 261 |
| Agentic & multi-agent architectures | 72 | 72 | 43 |
| Evaluation & benchmarking | 103 | 93 | 56 |
| Tool-mediated experimentation | 67 | 63 | 33 |
| Knowledge infrastructure & retrieval | 89 | 80 | 47 |
| Hypothesis & idea generation | 29 | 29 | 20 |
| Surveys & roadmaps | 78 | 67 | 38 |
| Symbolic & formal discovery | 38 | 36 | 24 |
