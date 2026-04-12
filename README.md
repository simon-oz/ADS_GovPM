# ADS_GovPM

**Agentic Discovery System - Governance and Publication Management**

A systematic framework for tracking, merging, and evaluating research papers on agentic autonomous discovery using multiple bibliographic data sources and LLM-based relevance judgment.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [Data Sources](#data-sources)
4. [Search Methodology](#search-methodology)
5. [Data Processing Pipeline](#data-processing-pipeline)
6. [LLM-Based Relevance Judgment](#llm-based-relevance-judgment)
7. [Cohen's Kappa Analysis](#cohens-kappa-analysis)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Output Files](#output-files)
11. [Understanding Results](#understanding-results)

---

## Project Overview

ADS_GovPM is a research data management pipeline designed to:

- **Aggregate** academic papers from multiple bibliographic databases (arXiv, Scopus, Web of Science)
- **Merge and standardize** metadata across different academic sources
- **Evaluate relevance** using Large Language Models (LLMs) as automated judges
- **Validate judgments** by calculating inter-rater reliability (Cohen's Kappa) against human evaluation

This project supports research in the domain of **agentic autonomous discovery**, focusing on papers that explore automated knowledge discovery systems powered by AI agents and large language models.

---

## Project Structure

```
ADS_GovPM/
│
├── data/
│   ├── input/                              # Raw input data from bibliographic databases
│   │   ├── arxiv-2026-03-28.csv           # Papers retrieved from arXiv
│   │   ├── scopus-2026-03-28.csv          # Papers retrieved from Scopus
│   │   ├── wos-2026-03-28.csv             # Papers retrieved from Web of Science
│   │   └── paper_list-2026-03-28.csv      # Combined paper list
│   │
│   └── output/                             # Processed results and analysis outputs
│       ├── cohens_kappa_results_comprehensive.csv  # Cohen's Kappa statistical analysis
│       ├── merged-2026-03-28.csv                    # Unified merged dataset
│       └── merged-2026-03-28_processed_filled_RJ.csv  # Dataset with relevance judgments
│
├── src/                                    # Source code for data processing pipeline
│   ├── search_arxiv.py                                # arXiv paper search and retrieval
│   ├── merge_files.py                                 # Multi-source data merging
│   ├── fill_empty_author_names.py                     # Author name completion
│   ├── relevant_judge_llms_clean.py                   # LLM-based relevance judgment
│   └── calculate_cohens_kappa_by_source_year.py       # Cohen's Kappa calculation
│
└── README.md                              # This file
```

---

## Data Sources

### 3.1 arXiv

| Attribute | Details |
|-----------|---------|
| **Source** | [arXiv.org](https://arxiv.org/) |
| **Access Method** | Programmatic search via `search_arxiv.py` |
| **Description** | Open-access archive for scholarly articles in physics, mathematics, computer science, and related fields |

### 3.2 Scopus

| Attribute | Details |
|-----------|---------|
| **Source** | [Scopus](https://www.scopus.com/pages/home) |
| **Access Method** | Manual search with exported results |
| **Description** | Abstract and citation database of peer-reviewed literature from Elsevier |

### 3.3 Web of Science (WoS)

| Attribute | Details |
|-----------|---------|
| **Source** | [Web of Science](https://www.webofscience.com/wos/woscc/smart-search) |
| **Access Method** | Manual search with exported results |
| **Description** | Citation index maintained by Clarivate Analytics covering multiple disciplines |

---

## Search Methodology

### 4.1 Search Criteria

All bibliographic searches (Scopus and Web of Science) employed a comprehensive two-component query structure to capture relevant literature on agentic autonomous discovery systems.

#### Topic Filter (Primary Concept)

```
"autonomous discovery" OR 
"autonomous scientific discovery" OR 
"automated discovery" OR 
"automated scientific discovery" OR 
"autonomous hypothesis generation" OR 
"autonomous knowledge discovery" OR 
"automated knowledge discovery"
```

#### Contextual Technology Filter (Enabling Technologies)

```
agentic OR 
agent OR 
"large language model" OR 
LLM OR 
"generative AI" OR 
genAI
```

#### Combined Query

The final search query combines both filters using Boolean AND:

```
(Topic Filter) AND (Technology Filter)
```

This approach ensures that retrieved papers address autonomous discovery concepts while specifically involving AI agents, large language models, or generative AI technologies.

### 4.2 Data Collection Date

All input data files are dated **2026-03-28**, indicating the date of the bibliographic search and data collection.

---

## Data Processing Pipeline

### 5.1 Step 1: Data Merging (`merge_files.py`)

**Purpose:** Combine paper records from multiple bibliographic sources into a unified dataset.

**Functionality:**
- Reads CSV files from arXiv, Scopus, and Web of Science
- Standardizes column names across different source formats
- Removes duplicate entries based on unique identifiers (DOI, title, etc.)
- Combines all records into a single consolidated file

**Input:**
- `data/input/arxiv-2026-03-28.csv`
- `data/input/scopus-2026-03-28.csv`
- `data/input/wos-2026-03-28.csv`

**Output:**
- `data/output/merged-2026-03-28.csv`

---

### 5.2 Step 2: Author Name Completion (`fill_empty_author_names.py`)

**Purpose:** Ensure complete author information in the merged dataset.

**Functionality:**
- Identifies records with empty "user full names" fields
- Attempts to populate missing author names from alternative metadata fields
- Validates author name completeness
- Updates the merged dataset with filled values

**Input:**
- `data/output/merged-2026-03-28.csv`

**Output:**
- Updated `data/output/merged-2026-03-28.csv` with complete author names

---

### 5.3 Step 3: LLM-Based Relevance Judgment (`relevant_judge_llms_clean.py`)

**Purpose:** Automatically assess whether each paper is relevant to the agentic autonomous discovery research topic.

**Functionality:**
- Processes each paper through multiple LLM judges
- Evaluates paper content (title, abstract, keywords) against relevance criteria
- Records relevance judgments from each model
- Includes human expert judgments for validation

**Relevance Criteria:**

> Papers are considered relevant if they address **"agentic autonomous discovery"** OR **"Automated knowledge discovery with agent"**

**Input:**
- `data/output/merged-2026-03-28.csv`

**Output:**
- `data/output/merged-2026-03-28_processed_filled_RJ.csv`

---

### 5.4 Step 4: Cohen's Kappa Calculation (`calculate_cohens_kappa_by_source_year.py`)

**Purpose:** Quantify agreement between LLM judgments and human evaluation.

**Functionality:**
- Calculates Cohen's Kappa statistic for each LLM model against human judgment
- Analyzes agreement patterns by source database
- Analyzes agreement patterns by publication year
- Generates comprehensive statistical reports

**Input:**
- `data/output/merged-2026-03-28_processed_filled_RJ.csv`

**Output:**
- `data/output/cohens_kappa_results_comprehensive.csv`

---

## LLM-Based Relevance Judgment

### 6.1 Judge Models

Three distinct Large Language Models are employed as automated judges:

| Model | Provider | Model Identifier | Purpose |
|-------|----------|------------------|---------|
| **Qwen3-30B-A3B** | Qwen/Alibaba | `Qwen/Qwen3-30B-A3B` | Primary automated judge |
| **Qwen2.5-14B-Instruct** | Qwen/Alibaba | `Qwen/Qwen2.5-14B-Instruct` | Secondary automated judge |
| **Phi-4-reasoning** | Microsoft | `microsoft/Phi-4-reasoning` | Reasoning-focused judge |

### 6.2 Relevance Assessment Protocol

Each paper is evaluated against the following relevance criteria:

**Core Topic:**
```
"agentic autonomous discovery" OR "Automated knowledge discovery with agent"
```

**Assessment Dimensions:**
1. **Primary Focus:** Does the paper center on autonomous discovery systems?
2. **Agentic Component:** Does the system employ AI agents for discovery?
3. **Automation Level:** How automated is the knowledge discovery process?
4. **LLM Integration:** Does the work utilize large language models?

### 6.3 Judgment Output

For each paper, the following judgments are recorded:

- **Qwen3-30B-A3B Judgment:** Relevant / Not Relevant
- **Qwen2.5-14B-Instruct Judgment:** Relevant / Not Relevant
- **Phi-4-reasoning Judgment:** Relevant / Not Relevant
- **Human Expert Judgment:** Relevant / Not Relevant

---

## Cohen's Kappa Analysis

### 7.1 What is Cohen's Kappa?

Cohen's Kappa (κ) is a statistical measure used to assess inter-rater reliability. It accounts for agreement occurring by chance, providing a more robust measure than simple percentage agreement.

**Formula:**

```
κ = (Po - Pe) / (1 - Pe)
```

Where:
- **Po** = Observed agreement proportion
- **Pe** = Expected agreement by chance

### 7.2 Interpretation Guidelines

| Kappa Value | Agreement Level |
|-------------|-----------------|
| **κ < 0.00** | Poor |
| **0.00 - 0.20** | Slight |
| **0.21 - 0.40** | Fair |
| **0.41 - 0.60** | Moderate |
| **0.61 - 0.80** | Substantial |
| **0.81 - 1.00** | Almost Perfect |

### 7.3 Analysis Dimensions

The Cohen's Kappa analysis examines:

1. **Overall Agreement:** Aggregate agreement across all papers
2. **By Model:** Individual agreement scores for each LLM vs. human
3. **By Source:** Agreement patterns for arXiv, Scopus, and WoS papers
4. **By Year:** Temporal analysis of agreement across publication years

---

## Installation

### 8.1 Prerequisites

- **Python:** Version 3.10 or higher
- **Package Manager:** pip or conda

### 8.2 Required Dependencies

Install the necessary Python packages:

```bash
# Core dependencies
pip install pandas>=1.5.0
pip install numpy>=1.21.0

# Optional: For enhanced CSV handling
pip install openpyxl>=3.0.0    # For Excel file support
```

### 8.3 Environment Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ADS_GovPM.git
cd ADS_GovPM

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 9.1 Quick Start

Run the complete pipeline sequentially:

```bash
# Step 1: Search and retrieve arXiv papers (if needed)
python src/search_arxiv.py

# Step 2: Merge all data sources
python src/merge_files.py

# Step 3: Fill missing author names
python src/fill_empty_author_names.py

# Step 4: Run LLM-based relevance judgment
python src/relevant_judge_llms_clean.py

# Step 5: Calculate Cohen's Kappa statistics
python src/calculate_cohens_kappa_by_source_year.py
```

### 9.2 Individual Script Usage

#### Search arXiv Papers

```bash
python src/search_arxiv.py
```

#### Merge Data Sources

```bash
python src/merge_files.py
```

#### Fill Author Names

```bash
python src/fill_empty_author_names.py --input data/output/merged-2026-03-28.csv
```

#### Run LLM Judgment

```bash
python src/relevant_judge_llms_clean.py 
```

#### Calculate Cohen's Kappa

```bash
python src/calculate_cohens_kappa_by_source_year.py 
```

### 9.3 Batch Processing

For processing large datasets, consider running scripts in parallel:

```bash
# Process multiple data files
for date in 2026-03-28 2026-03-29 2026-03-30; do
    python src/merge_files.py --date $date &
done
wait
```

---

## Output Files

### 10.1 Merged Dataset

**File:** `data/output/merged-YYYY-MM-DD.csv`

| Column | Description |
|--------|-------------|
| `title` | Paper title |
| `authors` | Author names |
| `user_full_names` | Complete author names (filled) |
| `year` | Publication year |
| `source` | Data source (arXiv/Scopus/WoS) |
| `doi` | Digital Object Identifier |
| `abstract` | Paper abstract |
| `keywords` | Paper keywords |
| `url` | Paper URL |

### 10.2 Processed Dataset with Relevance Judgments

**File:** `data/output/merged-YYYY-MM-DD_processed_filled_RJ.csv`

Extends the merged dataset with additional columns:

| Column | Description |
|--------|-------------|
| `relevance_qwen3_30b` | Relevance judgment by Qwen3-30B-A3B |
| `relevance_qwen2_5_14b` | Relevance judgment by Qwen2.5-14B-Instruct |
| `relevance_phi4` | Relevance judgment by Phi-4-reasoning |
| `relevance_human` | Human expert judgment |
| `relevance_consensus` | Consensus judgment (if applicable) |

### 10.3 Cohen's Kappa Results

**File:** `data/output/cohens_kappa_results_comprehensive.csv`

| Column | Description |
|--------|-------------|
| `model` | LLM model name |
| `kappa_score` | Cohen's Kappa score |
| `agreement_rate` | Observed agreement percentage |
| `source` | Bibliographic source |
| `year` | Publication year |
| `n_papers` | Number of papers analyzed |
| `p_value` | Statistical significance (if calculated) |

---

## Understanding Results

### 11.1 Interpreting Kappa Scores

When reviewing Cohen's Kappa results, consider:

1. **Model Comparison:** Compare kappa scores across different LLM models
2. **Source Analysis:** Identify which data sources show better LLM-human agreement
3. **Temporal Trends:** Observe if agreement varies by publication year
4. **Statistical Significance:** Consider the number of papers analyzed (n)

### 11.2 Quality Thresholds

Recommended quality thresholds for research applications:

| Application Context | Minimum Kappa |
|---------------------|---------------|
| Exploratory Research | κ ≥ 0.40 |
| Peer-Review Quality | κ ≥ 0.60 |
| Publication Standard | κ ≥ 0.70 |
| Gold Standard | κ ≥ 0.80 |


## Contact

For questions, suggestions, or collaborations:

- mailto:anton.klarin@curtin.edu.au
- mailto:d.zhu@curtin.edu.au

---

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{ADS_GovPM,
  author = {Anton Klarin, Dengya Zhu},
  title = {Autonomous discovery for science:evidence synthesis and a prescriptive model
},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/simon-oz/ADS_GovPM}}
}
```

---

*Last Updated: 2026-04-12*

