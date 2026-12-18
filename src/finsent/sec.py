"""Brand-new text from SEC EDGAR (Step 5): sentences from a company's earnings press release.

The notebook's procedure: ticker -> CIK, the company's 8-K with item 2.02 (results of
operations), its exhibit 99 press release, tables dropped, split into sentences, kept if
they hold a number and 10-40 words and aren't boilerplate, then 10 drawn with seed 2027.
The fetch is pinned to a filing date so the draw can be reproduced.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

BOILERPLATE = re.compile(r"forward-looking|safe harbor|conference call|webcast|www\.|http|@", re.I)


def extract_sentences(html: str) -> list[str]:
    """Candidate sentences from a press release, with the notebook's filters."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):  # financial tables hold numbers, not sentences
        table.decompose()
    blocks = [
        el.get_text(" ")
        for el in soup.find_all(["p", "li", "div"])
        if not el.find(["p", "li", "div"])
    ]
    sentences: list[str] = []
    for block in blocks:
        block = re.sub(r"\s+", " ", block).strip(" •·")
        sentences += re.split(r"(?<=[.!?])\s+(?=[A-Z])", block)
    keep = (
        t
        for t in sentences
        if 10 <= len(t.split()) <= 40 and re.search(r"\d", t) and not BOILERPLATE.search(t)
    )
    return list(dict.fromkeys(keep))


def draw(candidates: list[str], n: int = 10, seed: int = 2027) -> list[str]:
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} usable sentences; pick another filing")
    rng = np.random.default_rng(seed)
    return [str(t) for t in rng.choice(candidates, size=n, replace=False)]


def fetch_release(ticker: str, contact: str, filing_date: str | None = None) -> dict:
    """Download the press release (exhibit 99) of the company's earnings 8-K.

    ``filing_date`` pins a specific filing; without it, the latest one is used.
    """
    import requests

    headers = {"User-Agent": f"finsent research {contact}"}

    def get(url: str):
        for _ in range(3):
            r = requests.get(url, headers=headers, timeout=30)
            if r.status_code == 200:
                return r
            time.sleep(10)  # SEC limit: 10 requests a second
        r.raise_for_status()
        return r

    tickers = get("https://www.sec.gov/files/company_tickers.json").json()
    cik = next((int(t["cik_str"]) for t in tickers.values() if t["ticker"] == ticker.upper()), None)
    if not cik:
        raise ValueError(f"{ticker} not found at the SEC")
    recent = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    rows = zip(recent["form"], recent["items"], recent["filingDate"], strict=False)
    i = next(
        (
            k
            for k, (form, items, date) in enumerate(rows)
            if form == "8-K" and "2.02" in items and (filing_date is None or date == filing_date)
        ),
        None,
    )
    if i is None:
        raise ValueError(
            f"no earnings 8-K for {ticker}" + (f" on {filing_date}" if filing_date else "")
        )
    folder = (
        f"https://www.sec.gov/Archives/edgar/data/{cik}/"
        f"{recent['accessionNumber'][i].replace('-', '')}/"
    )
    files = [f["name"] for f in get(folder + "index.json").json()["directory"]["item"]]
    exhibit = next(
        (
            f
            for f in files
            if re.search(r"ex[-_]?99", f, re.I) and f.lower().endswith((".htm", ".html"))
        ),
        None,
    )
    if not exhibit:
        raise ValueError("no exhibit 99 in this filing")
    return {
        "ticker": ticker.upper(),
        "filing_date": recent["filingDate"][i],
        "accession": recent["accessionNumber"][i],
        "html": get(folder + exhibit).text,
    }


def load_labeled(path: Path) -> dict:
    """The pinned sentences and the owner's labels (written before running any model)."""
    d = json.loads(Path(path).read_text())
    if len(d["sentences"]) != len(d["labels"]):
        raise ValueError("one label per sentence")
    return d
