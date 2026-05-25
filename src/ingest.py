"""
Fetch PubMed abstracts via NCBI E-utilities (no API key required for <=3 req/s).
Saves raw abstracts to data/abstracts.json.
"""
import json
import time
import requests
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def search_pubmed(term: str, max_results: int) -> list[str]:
    """Return a list of PubMed IDs matching the search term."""
    params = {
        "db": "pubmed",
        "term": term,
        "retmax": max_results,
        "retmode": "json",
        "tool": "rag-pipeline",
        "email": config.PUBMED_EMAIL,
    }
    resp = requests.get(f"{config.PUBMED_BASE_URL}/esearch.fcgi", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()["esearchresult"]["idlist"]


def fetch_abstracts(pmids: list[str], batch_size: int = 100) -> list[dict]:
    """Fetch title + abstract for each PMID in batches."""
    records = []
    for i in tqdm(range(0, len(pmids), batch_size), desc="Fetching abstracts"):
        batch = pmids[i : i + batch_size]
        params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "rettype": "abstract",
            "retmode": "xml",
            "tool": "rag-pipeline",
            "email": config.PUBMED_EMAIL,
        }
        resp = requests.get(f"{config.PUBMED_BASE_URL}/efetch.fcgi", params=params, timeout=60)
        resp.raise_for_status()
        records.extend(_parse_xml(resp.text, batch))
        time.sleep(0.34)   # stay under NCBI's 3 req/s limit
    return records


def _parse_xml(xml_text: str, pmids: list[str]) -> list[dict]:
    """Parse PubMed XML into dicts with pmid, title, abstract."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    results = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        title_el = article.find(".//ArticleTitle")
        abstract_el = article.find(".//AbstractText")
        if pmid_el is None or abstract_el is None:
            continue
        abstract_text = "".join(abstract_el.itertext()).strip()
        if not abstract_text:
            continue
        results.append({
            "pmid": pmid_el.text,
            "title": "".join(title_el.itertext()).strip() if title_el is not None else "",
            "abstract": abstract_text,
            "text": (
                ("".join(title_el.itertext()).strip() + ". " if title_el is not None else "")
                + abstract_text
            ),
        })
    return results


def run(output_path: Path | None = None) -> list[dict]:
    output_path = output_path or config.DATA_DIR / "abstracts.json"
    print(f"Searching PubMed: '{config.PUBMED_SEARCH_TERM}' (max {config.PUBMED_MAX_RESULTS})")
    pmids = search_pubmed(config.PUBMED_SEARCH_TERM, config.PUBMED_MAX_RESULTS)
    print(f"Found {len(pmids)} PMIDs")
    abstracts = fetch_abstracts(pmids)
    print(f"Fetched {len(abstracts)} abstracts with non-empty text")
    with open(output_path, "w") as f:
        json.dump(abstracts, f, indent=2)
    print(f"Saved to {output_path}")
    return abstracts


if __name__ == "__main__":
    run()
