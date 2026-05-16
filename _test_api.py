"""Test OpenCitations COCI API for DOIs that Semantic Scholar missed."""
import requests, time

FAILED_DOIS = [
    "10.1007/s11165-019-09904-x",   # R04
    "10.1007/s11165-019-9861-9",     # R05
    "10.1007/s11191-019-00054-0",    # R06
    "10.1080/02635143.2019.1634040", # R07
    "10.1039/D2RP00290F",            # R08
    "10.1007/s11191-019-00084-8",    # R12
    "10.1080/09500693.2024.2428837", # R16
    "10.1080/1046560X.2020.1808757", # R19
    "10.1007/s11191-015-9782-6",     # R20
    "10.1080/1046560X.2019.1625572", # R21
]

# Test Semantic Scholar with references.title to see if references field is null vs empty
print("=== SEMANTIC SCHOLAR: references field type ===")
for doi in FAILED_DOIS[:3]:
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
    r = requests.get(url, params={"fields": "title,references"}, timeout=15)
    if r.status_code == 200:
        data = r.json()
        refs = data.get("references")
        print(f"  {doi}: references type={type(refs).__name__}, value={refs}")
    else:
        print(f"  {doi}: HTTP {r.status_code}")
    time.sleep(1.5)

print()

# Test OpenCitations COCI
print("=== OPENCITATIONS COCI ===")
for doi in FAILED_DOIS:
    url = f"https://opencitations.net/index/coci/api/v1/references/{doi}"
    r = requests.get(url, timeout=15)
    if r.status_code == 200:
        refs = r.json()
        print(f"  {doi}: {len(refs)} references found")
    else:
        print(f"  {doi}: HTTP {r.status_code}")
    time.sleep(1.0)

# Test CrossRef
print()
print("=== CROSSREF ===")
for doi in FAILED_DOIS[:5]:
    url = f"https://api.crossref.org/works/{doi}"
    r = requests.get(url, timeout=15)
    if r.status_code == 200:
        data = r.json()
        refs = data.get("message", {}).get("reference", [])
        print(f"  {doi}: {len(refs)} references in CrossRef")
    else:
        print(f"  {doi}: HTTP {r.status_code}")
    time.sleep(1.0)
