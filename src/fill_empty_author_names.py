"""Fill blank authors in the model responses from the merge and its original exports."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MERGED = Path("data/output/merged-2026-03-28.csv")
PREDICTIONS = MERGED.with_stem(f"{MERGED.stem}_RJ")
AUTHORS = "Author full names"


def read_records(path: Path) -> pd.DataFrame:
    """Keep the original text, including empty fields and multiline model responses."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for column in ("Title", AUTHORS):
        if column not in frame:
            raise ValueError(f"Missing column {column!r} in {path}")
    if frame["Title"].str.strip().eq("").any() or frame["Title"].duplicated().any():
        raise ValueError(f"Titles must be non-empty and unique in {path}")
    return frame


def author_lookup(original: Path) -> pd.Series:
    """Prefer the merge. For remaining blanks use unambiguous titles in the source exports."""
    merged = read_records(original).set_index("Title")
    lookup = merged[AUTHORS].copy()
    if original != (ROOT / MERGED).resolve() or "Source" not in merged:
        return lookup

    for code, name in (("S", "scopus"), ("W", "wos"), ("A", "arxiv")):
        missing = lookup.str.strip().eq("") & merged["Source"].str.contains(code, regex=False)
        path = ROOT / "data" / "input" / f"{name}-2026-03-28.csv"
        if not missing.any() or not path.is_file():
            continue
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        raw = raw.rename(columns={"Author Full Names": AUTHORS})
        pairs = raw.loc[raw[AUTHORS].str.strip().ne(""), ["Title", AUTHORS]].drop_duplicates()
        # Avoid silently choosing between different author lists for the same title.
        names = pairs.drop_duplicates("Title", keep=False).set_index("Title")[AUTHORS]
        lookup.loc[missing] = names.reindex(lookup.index[missing], fill_value="")
    return lookup


def fill_missing_author_names(processed_file, original_file, output_file):
    """Update only missing author names and write a separate CSV in the same row order."""
    source, original, target = ((ROOT / p).resolve() for p in (processed_file, original_file, output_file))
    if target in (source, original):
        raise ValueError("Choose an output path different from both input files.")
    if not source.is_file():
        raise FileNotFoundError(f"Missing Step 3 CSV: {source}. Check --input.")
    if not original.is_file():
        raise FileNotFoundError(f"Missing Step 2 CSV: {original}. Check --original.")

    records = read_records(source)
    lookup = author_lookup(original)
    if "Human_judge" in records:
        decisions = records["Human_judge"]
        if decisions.ne("").any() and not decisions.isin(["Relevant", "Not Relevant"]).all():
            raise ValueError("Human_judge must be entirely blank or contain a valid decision on every row.")

    missing = records[AUTHORS].str.strip().eq("")
    names = records["Title"].map(lookup).fillna("")
    recoverable = missing & names.str.strip().ne("")
    records.loc[recoverable, AUTHORS] = names[recoverable]

    # Always produce the Step 5 input, including when all available names are present.
    contents = records.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if target.exists():
        if target.read_bytes().replace(b"\r\n", b"\n") != contents.replace(b"\r\n", b"\n"):
            raise FileExistsError(f"Existing output differs: {target}. Choose another --output.")
        print(f"Verified existing output: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(contents)
        print(f"Saved: {target}")
    print(f"Records: {len(records)} | Author fields filled: {recoverable.sum()} | "
          f"Still blank: {(missing & ~recoverable).sum()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PREDICTIONS,
                        help="Step 3 model responses (default: %(default)s).")
    parser.add_argument("--original", type=Path, default=MERGED,
                        help="Step 2 author lookup (default: %(default)s).")
    parser.add_argument("--output", type=Path, help="Defaults to the input filename with _filled appended.")
    args = parser.parse_args(argv)
    target = args.output or args.input.with_stem(f"{args.input.stem}_filled")
    fill_missing_author_names(args.input, args.original, target)


if __name__ == "__main__":
    main()