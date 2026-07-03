"""SEC EDGAR data access layer.

All data comes from the SEC's free public APIs:
  - company_tickers.json  -> ticker/name -> CIK resolution
  - data.sec.gov/submissions -> filing history (find the latest 10-K)
  - EDGAR archives        -> the 10-K document itself (for Item 1A Risk Factors)
  - data.sec.gov/api/xbrl/companyfacts -> structured financial statement data

The SEC requires a User-Agent header identifying you (name/app + contact email)
and asks for no more than ~10 requests/second.
"""

import html
import json
import os
import re
import time
from functools import lru_cache

import requests

SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "CompetitorAnalysisAgent praveensamuel71@gmail.com"
)

_session = requests.Session()
_session.headers.update({"User-Agent": SEC_USER_AGENT})

_last_request_time = 0.0

# Cap on how much Item 1A text we return per company. Six companies' risk
# sections must fit comfortably in one model context alongside financials.
RISK_FACTOR_MAX_CHARS = 40_000


def _get(url: str) -> requests.Response:
    """GET with a polite rate limit (SEC allows ~10 req/s)."""
    global _last_request_time
    wait = 0.12 - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    resp = _session.get(url, timeout=30)
    _last_request_time = time.monotonic()
    resp.raise_for_status()
    return resp


@lru_cache(maxsize=1)
def ticker_map() -> dict:
    """Return {TICKER: {"cik": int, "title": str}} for all SEC registrants."""
    data = _get("https://www.sec.gov/files/company_tickers.json").json()
    return {
        row["ticker"].upper(): {"cik": row["cik_str"], "title": row["title"]}
        for row in data.values()
    }


def resolve_company(query: str) -> dict:
    """Resolve a ticker or company name to {name, ticker, cik}.

    Raises ValueError with suggestions if no confident match is found.
    """
    q = query.strip()
    tmap = ticker_map()

    if q.upper() in tmap:
        entry = tmap[q.upper()]
        return {"name": entry["title"], "ticker": q.upper(), "cik": entry["cik"]}

    q_lower = q.lower()
    exact = [
        (t, e) for t, e in tmap.items() if e["title"].lower() == q_lower
    ]
    if exact:
        t, e = exact[0]
        return {"name": e["title"], "ticker": t, "cik": e["cik"]}

    partial = [
        (t, e) for t, e in tmap.items() if q_lower in e["title"].lower()
    ]
    if len(partial) == 1:
        t, e = partial[0]
        return {"name": e["title"], "ticker": t, "cik": e["cik"]}
    if partial:
        # Prefer the shortest title (usually the parent company, e.g.
        # "Apple Inc." over "Apple Hospitality REIT, Inc.")
        partial.sort(key=lambda te: len(te[1]["title"]))
        t, e = partial[0]
        suggestions = [f'{e2["title"]} ({t2})' for t2, e2 in partial[:5]]
        result = {"name": e["title"], "ticker": t, "cik": e["cik"]}
        result["note"] = f"Best match among: {', '.join(suggestions)}"
        return result

    raise ValueError(
        f"No SEC registrant found matching '{query}'. "
        "Try the stock ticker, or check the company files with the SEC "
        "(foreign companies often file 20-F instead of 10-K)."
    )


def get_submissions(cik: int) -> dict:
    return _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()


def get_profile(cik: int) -> dict:
    """Company profile: name, industry (SIC), exchange, latest 10-K info."""
    subs = get_submissions(cik)
    filing = latest_filing(subs, "10-K")
    return {
        "name": subs.get("name"),
        "cik": cik,
        "sic": subs.get("sic"),
        "industry": subs.get("sicDescription"),
        "exchanges": subs.get("exchanges"),
        "tickers": subs.get("tickers"),
        "fiscal_year_end": subs.get("fiscalYearEnd"),
        "latest_10k_date": filing["filingDate"] if filing else None,
        "files_10k": filing is not None,
    }


def latest_filing(subs: dict, form: str = "10-K") -> dict | None:
    """Find the most recent filing of the given form in a submissions JSON."""
    recent = subs.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for i, f in enumerate(forms):
        if f == form:
            return {
                "accessionNumber": recent["accessionNumber"][i],
                "primaryDocument": recent["primaryDocument"][i],
                "filingDate": recent["filingDate"][i],
                "reportDate": recent.get("reportDate", [None] * len(forms))[i],
            }
    return None


_BLOCK_TAGS = (
    "p|div|br|hr|tr|td|th|li|table|thead|tbody|h[1-6]|section|article|ul|ol|"
    "dt|dd|blockquote|title"
)


def _strip_html(raw: str) -> str:
    """Convert filing HTML to plain text without heavy dependencies.

    Block-level tags become whitespace; inline tags (span, b, font, ...) are
    removed with NO space, since filings often wrap fragments of a single
    word in separate spans ("RIS</span><span>K FACTORS").
    """
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    text = re.sub(rf"(?is)</?(?:{_BLOCK_TAGS})\b[^>]*>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", "", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text)


def get_risk_factors(cik: int) -> dict:
    """Extract Item 1A (Risk Factors) from the company's latest 10-K."""
    subs = get_submissions(cik)
    filing = latest_filing(subs, "10-K")
    if filing is None:
        raise ValueError(
            f"{subs.get('name', cik)} has no 10-K on file with the SEC "
            "(foreign private issuers file 20-F instead)."
        )

    accession = filing["accessionNumber"].replace("-", "")
    url = (
        f"https://www.sec.gov/Archives/edgar/data/{cik}/"
        f"{accession}/{filing['primaryDocument']}"
    )
    text = _strip_html(_get(url).text)

    # Item 1A runs until Item 1B (or Item 2 if 1B is absent). The table of
    # contents also matches, so take the LONGEST candidate section.
    candidates = []
    for end_marker in (r"item\s*1b", r"item\s*2"):
        pattern = re.compile(
            r"item\s*1a[.:\-\s]*risk\s*factors(.*?)" + end_marker,
            re.IGNORECASE | re.DOTALL,
        )
        candidates.extend(m.group(1) for m in pattern.finditer(text))

    if not candidates:
        raise ValueError(
            f"Could not locate an 'Item 1A Risk Factors' section in the "
            f"latest 10-K ({url})."
        )

    section = max(candidates, key=len).strip()
    truncated = len(section) > RISK_FACTOR_MAX_CHARS
    if truncated:
        section = section[:RISK_FACTOR_MAX_CHARS]

    return {
        "company": subs.get("name"),
        "filing_date": filing["filingDate"],
        "period": filing.get("reportDate"),
        "source_url": url,
        "truncated": truncated,
        "risk_factors": section,
    }


# Concept -> candidate us-gaap XBRL tags, in order of preference.
_FINANCIAL_TAGS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
}

# Duration (income/cash flow) concepts need full-year periods; the rest are
# balance-sheet snapshots.
_DURATION_CONCEPTS = {
    "revenue", "gross_profit", "operating_income", "net_income",
    "research_and_development", "operating_cash_flow",
}


def get_financials(cik: int, years: int = 3) -> dict:
    """Key financial statement figures from the last `years` fiscal years,
    as reported in 10-K filings (via the XBRL companyfacts API)."""
    facts = _get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    ).json()
    gaap = facts.get("facts", {}).get("us-gaap", {})

    result: dict = {
        "company": facts.get("entityName"),
        "currency": "USD",
        "figures": {},
    }

    for concept, tags in _FINANCIAL_TAGS.items():
        for tag in tags:
            units = gaap.get(tag, {}).get("units", {})
            entries = units.get("USD", [])
            annual = {}
            for e in entries:
                if e.get("form") != "10-K" or e.get("fp") != "FY":
                    continue
                if concept in _DURATION_CONCEPTS:
                    start, end = e.get("start"), e.get("end")
                    if not start or not end:
                        continue
                    # keep only ~12-month periods (not quarterly durations)
                    y1, m1 = int(start[:4]), int(start[5:7])
                    y2, m2 = int(end[:4]), int(end[5:7])
                    months = (y2 - y1) * 12 + (m2 - m1)
                    if not 11 <= months <= 13:
                        continue
                key = e["end"]
                # later filings restate/repeat values; keep the latest filed
                if key not in annual or e.get("filed", "") > annual[key][1]:
                    annual[key] = (e["val"], e.get("filed", ""))
            if annual:
                latest = sorted(annual)[-years:]
                result["figures"][concept] = {k: annual[k][0] for k in latest}
                break  # first tag that yielded data wins

    if not result["figures"]:
        result["note"] = (
            "No standard us-gaap figures found. The company may use "
            "industry-specific tags (common for banks and insurers)."
        )
    return result


if __name__ == "__main__":
    # Smoke test: python edgar.py AAPL
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    info = resolve_company(target)
    print("Resolved:", json.dumps(info, indent=2))
    print("Profile:", json.dumps(get_profile(info["cik"]), indent=2))
    fin = get_financials(info["cik"])
    print("Financials:", json.dumps(fin, indent=2))
    rf = get_risk_factors(info["cik"])
    print(f"Risk factors: {len(rf['risk_factors'])} chars, "
          f"truncated={rf['truncated']}, from {rf['source_url']}")
    print(rf["risk_factors"][:500], "...")
