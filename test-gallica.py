#!/usr/bin/env python3
"""Smoke test for Gallica SRU search and the .texteBrut OCR endpoint.

Usage:
    uv run --with requests python test-gallica.py
    uv run --with requests python test-gallica.py --query 'gallica all "Titanic"'
    uv run --with requests python test-gallica.py --ark bpt6k5619759j

Does one SRU request and one OCR request; does not crawl or bulk download.
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests

SRU_URL = "https://gallica.bnf.fr/SRU"
DOCUMENTED_TEST_ARK = "bpt6k5619759j"
NS = {
    "srw": "http://www.loc.gov/zing/srw/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def get(session, url, *, params=None):
    try:
        response = session.get(url, params=params, timeout=40)
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error: {exc}") from exc
    print(f"URL: {response.url}")
    print(f"HTTP: {response.status_code}; Content-Type: {response.headers.get('Content-Type', 'unknown')}")
    if not response.ok:
        print(f"Response preview: {response.text[:800]!r}")
        response.raise_for_status()
    return response


def extract_arks(root):
    results = []
    for record in root.findall(".//srw:record", NS):
        title = record.findtext(".//dc:title", default="(untitled)", namespaces=NS)
        date = record.findtext(".//dc:date", default="", namespaces=NS)
        identifiers = [e.text or "" for e in record.findall(".//dc:identifier", NS)]
        ark = None
        for value in identifiers:
            match = re.search(r"(?:ark:/12148/)?(bpt6k[a-zA-Z0-9]+|btv1b[a-zA-Z0-9]+)", value)
            if match:
                ark = match.group(1)
                break
        results.append((title, date, ark))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default='gallica all "Titanic"', help="SRU CQL query")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--ark", default=DOCUMENTED_TEST_ARK,
                        help="Document ARK for OCR test (default: BnF documented example)")
    parser.add_argument("--page", type=int, default=1,
                        help="Start page for OCR; test requests just one page")
    args = parser.parse_args()
    if not (1 <= args.max_results <= 20) or args.page < 1:
        parser.error("--max-results must be 1..20 and --page must be positive")
    if not re.fullmatch(r"(?:bpt6k|btv1b)[a-zA-Z0-9]+", args.ark):
        parser.error("--ark must be a Gallica document identifier such as bpt6k5619759j")

    session = requests.Session()
    session.headers.update({"User-Agent": "TuringCollege-Gallica-API-Test/0.1 (educational research)",
                            "Accept": "application/xml, text/xml, text/plain, */*"})

    print("=== SRU search ===")
    response = get(session, SRU_URL, params={
        "version": "1.2", "operation": "searchRetrieve",
        "query": args.query, "maximumRecords": args.max_results, "startRecord": 1,
    })
    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as exc:
        raise RuntimeError(f"SRU response is not XML: {exc}; preview={response.text[:300]!r}") from exc
    total = root.findtext(".//srw:numberOfRecords", default="?", namespaces=NS)
    print(f"Total matching records: {total}")
    matches = extract_arks(root)
    for i, (title, date, ark) in enumerate(matches, 1):
        print(f"{i}. {title} | {date} | ARK: {ark or 'not found'}")
    if not matches:
        print("No records parsed; the SRU response may contain a diagnostic message.")

    print("\n=== .texteBrut OCR (one page) ===")
    ocr_url = f"https://gallica.bnf.fr/ark:/12148/{args.ark}/f{args.page}n1.texteBrut"
    response = get(session, ocr_url)
    print(f"Downloaded {len(response.content)} bytes")
    print("Text preview:\n" + response.text[:1600])
    if "html" in response.headers.get("Content-Type", "").lower():
        print("WARNING: OCR endpoint returned HTML rather than plain text.")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
