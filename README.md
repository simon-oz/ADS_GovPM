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
│   │   └── paper_list-2026-03-28_labelled.csv# Final curated and labelled paper list (162 references)
│   └── output/                               # Generated outputs from the processing pipeline
│       ├── merged-2026-03-28.csv             # Deduplicated and merged dataset (242 records)
│       ├── merged-2026-03-28_RJ.csv          # Merged dataset with LLM relevance judgment columns
│       ├── merged-2026-03-28_processed_filled_RJ.csv # Final processed dataset with filled author names and human judgments
│       ├── cohens_kappa_results_comprehensive.txt # Text file containing Cohen’s κ agreement results
│       └── classified_papers.csv             # Final dataset with theme assignments and candidate flags
```

## 1. Collect the three bibliographic datasets

Start with **only the three CSV files below** in `data/input/`. The `data/output/` directory can be empty. Run the commands from the project root with Python 3.12 and the packages in [requirements.txt](requirements.txt).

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

For each blank `Author full names` field in `data/output/merged-2026-03-28_RJ.csv`, the script looks up the exact `Title` in `data/output/merged-2026-03-28.csv` and copies the author names when available. It preserves existing names, row order and model responses.

Use `data/output/merged-2026-03-28_RJ_filled.csv` for Step 5 even if the script reports zero fields filled. The 10 records with blank author fields in the March collection appear only in Scopus. Their Scopus records also lack author names, so those fields remain blank.

## 5. Record the final human decisions

Open `data/output/merged-2026-03-28_RJ_filled.csv`. Check duplicate title variants before reviewing the predictions. The March review kept the `Grammar -based` version of the 2022 Samarasinghe et al. paper and removed the duplicate starting `Grammar-based`, leaving 241 records. Two more duplicated papers are "Probabilistic phase labelling and lattice refinement for autonomous materials research" and "Towards Teachable Autotelic Agents" which will be considered in next step.

Another subtle duplicated paper is "Emergent autonomous scientific research capabilities of large language models" which although with different name with "Autonomous chemical research with large language models", the former is just a pre-print version so it will also be excluded from the final paper list.

Read the model responses, title and abstract, consulting the full paper where needed. Assess whether each paper describes or evaluates agent planning, reasoning or feedback in scientific discovery. Enter `Relevant` or `Not Relevant` in `Human_judge` for every retained record. Preserve the three model response columns and both classes of human decisions.

Save this completed copy as `data/output/merged-2026-03-28_processed_filled_RJ.csv` in UTF-8 CSV format. Steps 6 and 7 read this file. The final March review had 88 relevant and 153 non-relevant records. Fresh predictions and human judgements can differ.

## 6. Manually curate the paper list

The step manually adds human relevant judgement for each paper. A total of 84 papers are finally decided as Relevant by Human judges. Note, three papers earlier than 2022 will also be excluded from the final paper list file `data/input/paper_list-2026-03-28_labelled.csv`.

This step results in the new file data/output/merged-2026-03-28_processed_filled_RJ.csv
Current dataset therefore contains 84 screened relevant papers + 59 manually added relevant papers + 19 supporting references = 162 references

## 7. Calculate Cohen’s κ

```bash
python src/calculate_cohens_kappa_by_source_year.py
```

The script compares each model with the human decisions on all records retained in Step 5. It writes `data/output/cohens_kappa_results_comprehensive.txt` with overall, source and post-2023 comparisons. If a response is flagged, check that it contains a single explicit decision such as `Relevance: Relevant` or `Relevance: Not Relevant`.


## 8. Prepare the labelled paper list

Save the manually curated list as `data/input/paper_list-2026-03-28_labelled.csv` in UTF-8. Use one row per reference with a unique `Title`, its `Abstract` and a `Label`. The March file also includes `Publication Year` and `Author`.

| Label | Origin | March references | Discovery candidate |
| --- | --- | ---: | --- |
| `Relevant` | Screened papers retained in Step 6 | 84 | Yes |
| `MA` | Manually added discovery papers | 59 | Yes |
| `MO` | Manually added supporting references | 19 | No |

## 9. Calculate theme statistics

```bash
python src/paper_theme_assign.py
```

Run this command once from the project root. It reads the labelled CSV from Step 8, searches each title and abstract using the seven keyword lists, and saves both groups in `data/output/classified_papers.csv`.

Each row is one `Title` and `Theme` assignment. Keep all rows for the full list, or filter `IsCandidate` to `True` for papers labelled `Relevant` or `MA`. The `Label` column preserves the source label.

For each theme, `AllPapersWithTheme` and `CandidatesWithTheme` give the two paper counts side by side. These counts repeat on each row for that theme. Read them once per theme. The terminal also shows the counts for all seven themes, including any with zero matches.

| March results | All references | Discovery candidates |
| --- | ---: | ---: |
| Papers | 162 | 143 |
| Papers with at least one theme | 158 | 142 |
| Papers without a theme | 4 | 1 |
| Theme assignments | 558 | 514 |

A paper can match several themes. Papers without matches count towards the paper totals and have no assignment rows in the CSV.
