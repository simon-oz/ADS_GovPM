"""
Search arXiv database with key phrases.

This script builds a query from two lists of phrases, searches the arXiv API,
and saves the results (title, abstract, authors, etc.) to a CSV file.
It uses exponential backoff to gracefully handle rate‑limiting (429) and
temporary server errors (503).
"""

import arxiv
import pandas as pd
import time
import os
from datetime import datetime
from typing import Any, List, Dict


MAX_RESULTS = 500
# Use smaller page size to reduce server load and avoid timeouts
PAGE_SIZE = 25

# Path to the data/input folder (sibling to src/)
DATA_INPUT_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "input"
)

def generate_arxiv_query(list_a: List[str], list_b: List[str]) -> str:
    """
    Generate an arXiv API search query string that searches both the title (ti)
    and abstract (abs) for phrases in list_a AND list_b.

    The query uses a compact format:
        (ti:(phrase1 OR phrase2 ...) OR abs:(phrase1 OR phrase2 ...)) AND ...

    Parameters
    ----------
    list_a : List[str]
        First set of phrases.
    list_b : List[str]
        Second set of phrases.

    Returns
    -------
    str
        A query string suitable for arxiv.Search.
    """

    def format_phrases_group(phrases: List[str]) -> str:
        """Return a compact OR group for the given phrases."""
        quoted_phrases = [f'"{p}"' for p in phrases]
        return '(' + ' OR '.join(quoted_phrases) + ')'

    group_a = format_phrases_group(list_a)
    group_b = format_phrases_group(list_b)

    s1 = f'(ti:{group_a} OR abs:{group_a})'
    s2 = f'(ti:{group_b} OR abs:{group_b})'

    return f"{s1} AND {s2}"


def _fetch_with_backoff(
    search: arxiv.Search,
    client: arxiv.Client,
    retries: int = 6,
    base_sleep: int = 10
) -> List[arxiv.Result]:
    """
    Fetch search results with exponential backoff on HTTP 429/503 errors.

    Parameters
    ----------
    search : arxiv.Search
        The search object.
    client : arxiv.Client
        API client with internal retries disabled.
    retries : int
        Maximum number of retry attempts.
    base_sleep : int
        Initial sleep duration (seconds) before first retry.

    Returns
    -------
    List[arxiv.Result]
        List of paper results.

    Raises
    ------
    arxiv.HTTPError
        If the error persists after all retries.
    """
    for attempt in range(retries):
        try:
            return list(client.results(search))
        except arxiv.HTTPError as err:
            if err.status in (429, 503) and attempt < retries - 1:
                sleep_for = base_sleep * (2 ** attempt)
                print(
                    f"arXiv returned {err.status}; sleeping {sleep_for}s "
                    f"then retrying ({attempt + 1}/{retries})..."
                )
                time.sleep(sleep_for)
            else:
                raise


def search_arxiv_multiple_phrases(
    search_query: str,
    max_results: int = MAX_RESULTS
) -> pd.DataFrame:
    """
    Execute a single arXiv search with the given query and return a DataFrame.

    Uses a client with disabled internal retries and relies on
    _fetch_with_backoff for robust error handling.

    Parameters
    ----------
    search_query : str
        The query string for arXiv.
    max_results : int
        Maximum number of results to fetch.

    Returns
    -------
    pd.DataFrame
        Columns: ID, Title, Abstract, Authors, Published Date, Year,
                 Primary Category, Subjects, PDF URL.
    """
    client = arxiv.Client(
        page_size=PAGE_SIZE,
        delay_seconds=3.5,
        num_retries=0
    )

    search = arxiv.Search(
        query=search_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    results = _fetch_with_backoff(search, client)
    print(f"Found {len(results)} results.")

    data_list: List[Dict[str, Any]] = []
    for result in results:
        data_list.append({
            'ID': result.entry_id.split('/abs/')[-1],
            'Title': result.title,
            'Abstract': result.summary,
            'Authors': ', '.join([author.name for author in result.authors]),
            'Published Date': result.published.strftime('%Y-%m-%d'),
            'Year': result.published.strftime('%Y'),
            'Primary Category': result.primary_category,
            'Subjects': result.categories,
            'PDF URL': result.pdf_url
        })

    return pd.DataFrame(data_list)


if __name__ == "__main__":
    # Define the two phrase lists
    list_A = [
        "autonomous discovery",
        "autonomous scientific discovery",
        "Automated scientific discovery",
        "Automated discovery",
        "Autonomous hypothesis generation",
        "Autonomous knowledge discovery",
        "Automated knowledge discovery"
    ]

    list_B = [
        "agentic",
        "agent",
        "llm",
        "large language model",
        "generative ai",
        "genai"
    ]

    # Build the compact query string
    query_q = generate_arxiv_query(list_A, list_B)
    print("Generated Query String (compact):")
    print(query_q)

    # Perform the search
    df = search_arxiv_multiple_phrases(query_q)

    # Save results to CSV
    output_file = os.path.join(
        DATA_INPUT_FOLDER,
        f"arxiv-{datetime.now().strftime('%Y-%m-%d')}.csv"
    )

    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\nFinal results saved to {output_file}")
