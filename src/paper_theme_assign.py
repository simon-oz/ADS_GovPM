"""Assign themes once and compare all references with discovery candidates."""

import argparse
import re
from pathlib import Path
from time import time_ns

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_LIST = ROOT / "data/input/paper_list-2026-03-28_labelled.csv"
OUTPUT_FILE = ROOT / "data/output/classified_papers.csv"
REVIEWED = ROOT / "data/output/merged-2026-03-28_processed_filled_RJ.csv"

LABELS = ("Relevant", "Not Relevant", "MA", "MO")
CANDIDATE_LABELS = ("Relevant", "MA")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
THRESHOLD = 0.5

# Preserve the original keyword order and the trailing space in "mas ".
KEYWORDS = {
    "Agentic & multi-agent architectures": (
        "multi-agent", "agentic", "swarm", "collaboration", "role-based",
        "agent laboratory", "autonomous agent", "agent workflow", "mas ",
    ),
    "Evaluation & benchmarking": (
        "benchmark", "evaluate", "metric", "assess", "performance",
        "score", "ranking", "validation", "leaderboard", "dataset",
    ),
    "Tool-mediated experimentation": (
        "tool", "robot", "hardware", "lab automation", "api", "execution",
        "self-driving lab", "cactus", "instrument", "action",
    ),
    "Knowledge infrastructure & retrieval": (
        "rag", "retrieval", "database", "knowledge graph", "literature",
        "corpus", "synthesis", "search", "embedding", "context",
    ),
    "Surveys & roadmaps": (
        "survey", "roadmap", "review", "landscape", "perspective",
        "outlook", "taxonomy", "state-of-the-art", "systematic mapping",
    ),
    "Hypothesis & idea generation": (
        "hypothesis", "idea generation", "novelty", "abduction", "brainstorm",
        "inspiration", "creativity", "proposal", "discovery process",
    ),
    "Symbolic & formal discovery": (
        "symbolic", "formal", "equation", "logic", "mathematical",
        "theorem", "formula", "deduction", "verification", "falsification",
    ),
}

# A boundary only on the left allows "searching" but excludes "research".
KEYWORD_PATTERNS = {
    theme: re.compile(r"\b(?:" + "|".join(re.escape(word) for word in words) + ")")
    for theme, words in KEYWORDS.items()
}

DESCRIPTIONS = {
    "Agentic & multi-agent architectures": (
        "Agentic systems, multi-agent collaboration, role separation, agent coordination, "
        "autonomous research agents"
    ),
    "Evaluation & benchmarking": (
        "Benchmarking, evaluation metrics, performance assessment, LLM-as-a-judge, research benchmarks"
    ),
    "Tool-mediated experimentation": (
        "Tool use, code execution, laboratory automation, experimental design, autonomous experimentation"
    ),
    "Knowledge infrastructure & retrieval": (
        "Retrieval-augmented generation, knowledge graphs, literature retrieval, information synthesis"
    ),
    "Surveys & roadmaps": "Survey, roadmap, review, taxonomy, conceptual framework, agenda setting",
    "Hypothesis & idea generation": (
        "Hypothesis generation, idea discovery, novelty assessment, research question formulation"
    ),
    "Symbolic & formal discovery": (
        "Symbolic regression, equation discovery, formal methods, mathematical discovery, interpretable models"
    ),
}


def keyword_themes(text):
    text = text.lower()
    return [theme for theme, pattern in KEYWORD_PATTERNS.items() if pattern.search(text)]


def semantic_themes(texts, model_dir=None):
    """Encode papers in batches and compare them with the seven original descriptions."""
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError as exc:
        raise ImportError("Install sentence-transformers for --method semantic.") from exc

    if model_dir is None:
        model = SentenceTransformer(MODEL, revision=MODEL_REVISION)
    else:
        model = SentenceTransformer(str(ROOT / Path(model_dir).expanduser()), local_files_only=True)
    themes = model.encode(list(DESCRIPTIONS.values()), convert_to_tensor=True)
    papers = model.encode(texts, convert_to_tensor=True)
    scores = util.cos_sim(papers, themes).tolist()
    return [
        [theme for theme, score in zip(DESCRIPTIONS, row, strict=True) if score >= THRESHOLD]
        for row in scores
    ]


def default_output(method, labels):
    name = OUTPUT_FILE.stem
    if method == "semantic":
        name += "_semantic"
    for label in LABELS:
        if labels and label in labels:
            name += "_" + label.lower().replace(" ", "_")
    return OUTPUT_FILE.with_stem(name)


def same_file(a, b):
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def summarise(papers, assignments):
    """Include papers with no matching themes in the paper totals."""
    matched = assignments["Title"].nunique()
    counts = assignments["Theme"].value_counts()
    return {
        "Papers": len(papers),
        "Papers with themes": matched,
        "Papers without themes": len(papers) - matched,
        "Theme assignments": len(assignments),
        **{theme: counts.get(theme, 0) for theme in KEYWORDS},
    }


def classify(input_file=PAPER_LIST, output_file=None, *, method="keyword", labels=None, model_dir=None):
    if method not in ("keyword", "semantic"):
        raise ValueError("Choose keyword or semantic.")
    if model_dir is not None and method != "semantic":
        raise ValueError("--model-dir requires --method semantic.")
    if labels is not None and (not labels or not set(labels).issubset(LABELS)):
        raise ValueError(f"Choose one or more labels from {LABELS}.")

    source = ROOT / Path(input_file).expanduser()
    target = default_output(method, labels) if output_file is None else ROOT / Path(output_file).expanduser()
    summary_file = target.with_name(f"{target.stem}_summary.txt")
    for path in (target, summary_file):
        if same_file(path, REVIEWED):
            raise ValueError("The preserved final reviewed CSV cannot be an output.")
        if same_file(path, source):
            raise ValueError("Input and output must be different files.")
        if path.is_symlink() or (output_file is not None and path.exists()):
            raise FileExistsError(f"Choose a new --output path. Already exists: {path}")

    frame = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "Title" not in frame or frame["Title"].str.strip().eq("").any() or frame["Title"].duplicated().any():
        raise ValueError("The paper list must contain non-empty, unique Title values.")
    if "Abstract" not in frame:
        raise ValueError("The paper list must contain an Abstract column.")
    if "Label" not in frame and same_file(source, PAPER_LIST):
        raise ValueError("The labelled paper list needs a Label column to identify candidates.")
    if "Label" in frame and not frame["Label"].isin(LABELS).all():
        raise ValueError(f"Blank or unknown Label in the paper list. Expected one of {LABELS}.")
    if labels:
        if "Label" not in frame:
            raise ValueError("Filtering requires a Label column.")
        frame = frame.loc[frame["Label"].isin(labels)]
    if frame.empty:
        raise ValueError("No papers selected. Check the input and --labels.")

    texts = (frame["Title"] + " " + frame["Abstract"]).tolist()
    if method == "semantic":
        assignments = semantic_themes(texts, model_dir)
    else:
        assignments = map(keyword_themes, texts)

    pairs = [(title, theme) for title, themes in zip(frame["Title"], assignments, strict=True)
             for theme in themes]
    result = pd.DataFrame(pairs, columns=["Title", "Theme"])
    group = "Selected papers" if labels else "All papers"
    summary = pd.DataFrame({group: summarise(frame, result)})

    # Derive the candidate subset from the same assignments, including for semantic runs.
    if labels is None and "Label" in frame:
        result["Label"] = result["Title"].map(frame.set_index("Title")["Label"])
        result["IsCandidate"] = result["Label"].isin(CANDIDATE_LABELS)
        candidates = frame.loc[frame["Label"].isin(CANDIDATE_LABELS)]
        summary["Candidates"] = summarise(candidates, result.loc[result["IsCandidate"]])
        result["AllPapersWithTheme"] = result["Theme"].map(summary["All papers"])
        result["CandidatesWithTheme"] = result["Theme"].map(summary["Candidates"])

    target.parent.mkdir(parents=True, exist_ok=True)
    contents = result.to_csv(index=False).encode("utf-8")
    # Keep the saved report portable when sharing the project.
    display = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
    lines = []
    if output_file is None and target.exists() and target.read_bytes() != contents:
        backup = target.with_name(f"{target.name}.{time_ns()}.bak")
        target.rename(backup)
        lines.append(f"Previous output saved to {display.with_name(backup.name)}")
    if output_file is not None or not target.exists():
        with target.open("xb") as handle:
            handle.write(contents)
    lines.extend([
        f"Theme assignment method: {method}",
        summary.to_string(),
        f"Saved: {display}",
        f"Summary: {display.with_name(summary_file.name)}",
    ])
    report = "\n".join(lines) + "\n"
    with summary_file.open("w" if output_file is None else "x", encoding="utf-8") as handle:
        handle.write(report)
    print(report, end="")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=PAPER_LIST, help="CSV with Title, Abstract and Label for both groups.")
    parser.add_argument("--output", help="New CSV path. A matching <stem>_summary.txt is saved alongside it.")
    parser.add_argument("--method", choices=("keyword", "semantic"), default="keyword")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--labels", nargs="+", choices=LABELS, help="Include only these Label values.")
    selection.add_argument("--candidates-only", dest="labels", action="store_const",
                           const=CANDIDATE_LABELS, help="Optional export of only Relevant and MA assignments.")
    parser.add_argument("--model-dir", help="Local MiniLM directory for offline semantic analysis.")
    args = parser.parse_args(argv)
    classify(args.input, args.output, method=args.method, labels=args.labels, model_dir=args.model_dir)


if __name__ == "__main__":
    main()
