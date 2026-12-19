# ADS_GovPM | 28 March 2026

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

## 3. Generate model relevance judgments

```bash
python src/relevant_judge_llms_clean.py \
    --input data/output/merged-2026-03-28.csv
```

Each of the three models receives the title, the first 350 characters of the abstract and the author keywords. The script carries the 242 merged records and their author fields into `data/output/merged-2026-03-28_RJ.csv`. It adds three `Relevance_*` response columns and a blank `Human_judge` column for Step 5.

The first run downloads any missing models. The script excludes NVIDIA T1000 GPUs in both CUDA modes. The default `--device auto` uses the remaining visible GPUs when available and can put some layers on the CPU. The script prints the placement for each model. Append `--device cuda` to require GPU use or `--device cpu` to run on the CPU.

## 4. Fill missing author names

Run this step before human review. The author names come from the three original exports through the merged file created in Step 2.

```bash
python src/fill_empty_author_names.py
```

For each blank `Author full names` field in `data/output/merged-2026-03-28_RJ.csv`, the script looks up the exact `Title` in `data/output/merged-2026-03-28.csv` and copies the author names when available. It preserves existing names, row order and model responses.

Use `data/output/merged-2026-03-28_RJ_filled.csv` for Step 5 even if the script reports zero fields filled. The 10 records with blank author fields in the March collection appear only in Scopus. Their Scopus records also lack author names, so those fields remain blank.

## 5. Record the final human decisions

Open `data/output/merged-2026-03-28_RJ_filled.csv`. Check duplicate title variants before reviewing the predictions. The March review kept the `Grammar -based` version of the 2022 Samarasinghe et al. paper and removed the duplicate starting `Grammar-based`, leaving 241 records.

Read the model responses, title and abstract, consulting the full paper where needed. Assess whether each paper describes or evaluates agent planning, reasoning or feedback in scientific discovery. Enter `Relevant` or `Not Relevant` in `Human_judge` for every retained record. Preserve the three model response columns and both classes of human decisions.

Save this completed copy as `data/output/merged-2026-03-28_processed_filled_RJ.csv` in UTF-8 CSV format. Steps 6 and 7 read this file. The final March review had 88 relevant and 153 non-relevant records. Fresh predictions and human judgments can differ.

## 6. Manually curate the paper list

The step manually adds human relevant judgment for each paper. A total of 86 papers are finially decided as Relevant by Human judges.  

This step results in the new file data/output/merged-2026-03-28_processed_filled_RJ.csv


## 7. Calculate Cohen’s κ

```bash
python src/calculate_cohens_kappa_by_source_year.py
```

The script compares each model with the human decisions on all records retained in Step 5. It writes `data/output/cohens_kappa_results_comprehensive.txt` with overall, source and post-2023 comparisons. If a response is flagged, check that it contains a single explicit decision such as `Relevance: Relevant` or `Relevance: Not Relevant`.


## 8. Manually create a final paper list with provenance tag


Create the following two UTF-8 CSV files **at this step**. Use one row per reference and the same unique `Title` values in both. The authors added 60 discovery candidates and 19 supporting references, yielding **164 references** in total and **145 discovery candidates**. Reproducing these counts depends on the manual selections.

| File to create | Required columns | What to enter |
| --- | --- | --- |
| `data/input/paper_list-2026-03-28.csv` | `Title`, `Abstract` | The curated title and abstract for each reference, including additions. |
| `data/input/paper_list-2026-03-28_labels.csv` | `Title`, `ReviewedTitle`, `Label` | For screened entries, copy the exact Step 5 title into `ReviewedTitle` and the human decision into `Label`. For additions, leave `ReviewedTitle` blank and use `MA` or `MO` to represent the paper is about ASD or othe topics. |


## 9. Calculate theme statistics

```bash
python src/paper_theme_assign.py
python src/paper_theme_assign.py --candidates-only
```

Both commands read `data/output/selected_references.csv` from Step 6. The script searches titles and abstracts using seven keyword lists and writes one row per matching theme. A reference can match several themes.

| Output in `data/output/` | Group | March references | March assignments |
| --- | --- | ---: | ---: |
| `classified_papers.csv` | All selected references | 164 | 563 |
| `classified_candidates.csv` | Screened positives and `MA` | 145 | 519 |