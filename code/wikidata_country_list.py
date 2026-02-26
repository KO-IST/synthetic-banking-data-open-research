import json
import time
import random
from pathlib import Path
import urllib.parse
import urllib.request
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

def _http_get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": "SyntheticDataCountryList/1.0 (local-script)",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
def run_sparql(query: str, sleep_s: float = 0.8, retries: int = 3) -> dict:
    params = urllib.parse.urlencode({"query": query, "format": "json"})
    url = f"{WIKIDATA_SPARQL}?{params}"
    last_err = None
    for attempt in range(retries):
        try:
            data = _http_get_json(url)
            time.sleep(sleep_s + random.random() * 0.2)
            return data
        except Exception as e:
            last_err = e
            time.sleep((attempt + 1) * 2.0)
    raise RuntimeError(f"SPARQL failed after {retries} attempts: {last_err}")

def build_country_iso2_to_qid() -> dict:
    """
    Returns mapping:
      {
        "DE": {"qid": "Q183", "label": "Germany"},
        ...
      }
    Only includes items that have ISO 3166-1 alpha-2 code (P297).
    """
    query = """
    SELECT ?country ?countryLabel ?iso2 WHERE {
      ?country wdt:P31 wd:Q6256 .        # instance of country
      ?country wdt:P297 ?iso2 .          # ISO 3166-1 alpha-2
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    """
    data = run_sparql(query)
    rows = data.get("results", {}).get("bindings", [])
    out = {}
    for r in rows:
        iso2 = (r.get("iso2", {}) or {}).get("value", "")
        country_uri = (r.get("country", {}) or {}).get("value", "")
        label = (r.get("countryLabel", {}) or {}).get("value", "")
        iso2 = iso2.strip().upper()
        if not iso2 or len(iso2) != 2:
            continue
        if not country_uri.startswith("http://www.wikidata.org/entity/"):
            continue
        qid = country_uri.rsplit("/", 1)[-1].strip()
        if not qid.startswith("Q"):
            continue
        out.setdefault(iso2, {"qid": qid, "label": label})
    return dict(sorted(out.items(), key=lambda kv: kv[0]))

def main():
    out_path = Path("data/wikidata_countries_iso2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mapping = build_country_iso2_to_qid()
    out_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(mapping)} countries to: {out_path}")
    for k in list(mapping.keys())[:12]:
        print(k, "->", mapping[k])

if __name__ == "__main__":
    main()
