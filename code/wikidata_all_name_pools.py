import json
import time
import random
from pathlib import Path
from typing import Dict, List, Optional
import urllib.parse
import urllib.request
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
Q_FAMILY_NAME = "Q101352"
Q_MALE_GIVEN_NAME = "Q12308941"
Q_FEMALE_GIVEN_NAME = "Q11879590"
Q_UNISEX_GIVEN_NAME = "Q3409032" 
P_INSTANCE_OF = "P31"
P_LANGUAGE = "P407"
P_OFFICIAL_LANGUAGE = "P37"
def _http_get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": "SyntheticDataNamePool/1.2 (wikidata polite)",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
def run_sparql(query: str, sleep_s: float = 0.9, retries: int = 4) -> dict:
    params = urllib.parse.urlencode({"query": query, "format": "json"})
    url = f"{WIKIDATA_SPARQL}?{params}"

    last_err = None
    for attempt in range(retries):
        try:
            data = _http_get_json(url)
            time.sleep(sleep_s + random.random() * 0.3)  # throttle
            return data
        except Exception as e:
            last_err = e
            time.sleep((attempt + 1) * 2.5)
    raise RuntimeError(f"SPARQL failed after {retries} attempts: {last_err}")
def extract_values(sparql_json: dict, key: str) -> List[str]:
    rows = sparql_json.get("results", {}).get("bindings", [])
    out: List[str] = []
    for r in rows:
        v = r.get(key, {}).get("value")
        if v:
            out.append(str(v).strip())
    return sorted(set(out))
def extract_labels(sparql_json: dict, key: str = "nameLabel") -> List[str]:
    return extract_values(sparql_json, key)
def q_country_official_languages(country_qid: str) -> str:
    return f"""
    SELECT ?lang WHERE {{
      wd:{country_qid} wdt:{P_OFFICIAL_LANGUAGE} ?lang .
    }}
    """
def q_given_names_by_language_and_type(lang_qid: str, given_type_qid: str, limit: int) -> str:
    return f"""
    SELECT ?nameLabel WHERE {{
      ?name wdt:{P_INSTANCE_OF} wd:{given_type_qid} ;
            wdt:{P_LANGUAGE} wd:{lang_qid} .
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT {int(limit)}
    """
def q_family_names_by_language(lang_qid: str, limit: int) -> str:
    return f"""
    SELECT ?nameLabel WHERE {{
      ?name wdt:{P_INSTANCE_OF} wd:{Q_FAMILY_NAME} ;
            wdt:{P_LANGUAGE} wd:{lang_qid} .
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT {int(limit)}
    """
def build_pool_for_country(country_qid: str, limit_each: int = 600) -> Optional[Dict[str, List[str]]]:
    langs_json = run_sparql(q_country_official_languages(country_qid))
    lang_uris = extract_values(langs_json, "lang")
    lang_qids = [u.rsplit("/", 1)[-1] for u in lang_uris if "/entity/" in u]
    if not lang_qids:
        return None
    male_first, female_first, unisex_first, last = set(), set(), set(), set()
    for lqid in lang_qids[:3]:
        male_first.update(
            extract_labels(run_sparql(q_given_names_by_language_and_type(lqid, Q_MALE_GIVEN_NAME, limit_each)))
        )
        female_first.update(
            extract_labels(run_sparql(q_given_names_by_language_and_type(lqid, Q_FEMALE_GIVEN_NAME, limit_each)))
        )
        unisex_first.update(
            extract_labels(run_sparql(q_given_names_by_language_and_type(lqid, Q_UNISEX_GIVEN_NAME, limit_each)))
        )

        last.update(extract_labels(run_sparql(q_family_names_by_language(lqid, limit_each))))
    return {
        "male_first": sorted(male_first),
        "female_first": sorted(female_first),
        "unisex_first": sorted(unisex_first),
        "last": sorted(last),
        "languages_used": lang_qids[:3],
    }
def main():
    project_root = Path(__file__).resolve().parents[1]
    countries_path = project_root / "data" / "wikidata_countries_iso2.json"
    out_dir = project_root / "data" / "name_pools_lang"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not countries_path.exists():
        raise FileNotFoundError(
            f"Missing {countries_path}. Run your country ISO builder first (wikidata_country_list.py)."
        )
    countries = json.loads(countries_path.read_text(encoding="utf-8"))
    limit_each = 500
    min_male_required = 20
    min_female_required = 20
    min_last_required = 80
    report = {"ok": {}, "skipped_small": {}, "errors": {}}
    iso2_list = sorted(countries.keys())
    print(f"Countries to process: {len(iso2_list)}")
    for i, iso2 in enumerate(iso2_list, start=1):
        qid = countries[iso2]["qid"]
        label = countries[iso2].get("label", "")
        out_file = out_dir / f"{iso2}.json"
        if out_file.exists():
            print(f"[{i:03d}/{len(iso2_list)}] skip existing {iso2}")
            continue
        print(f"[{i:03d}/{len(iso2_list)}] fetch {iso2} ({label}) {qid}")
        try:
            pool = build_pool_for_country(qid, limit_each=limit_each)
            if not pool:
                report["skipped_small"][iso2] = {"label": label, "qid": qid, "reason": "no official languages"}
                print("   -> no official languages found, skip")
                continue
            n_male = len(pool["male_first"])
            n_female = len(pool["female_first"])
            n_last = len(pool["last"])
            if n_male < min_male_required or n_female < min_female_required or n_last < min_last_required:
                report["skipped_small"][iso2] = {
                    "label": label,
                    "qid": qid,
                    "counts": {"male_first": n_male, "female_first": n_female, "last": n_last},
                    "languages_used": pool.get("languages_used", []),
                    "reason": "insufficient male/female/last names",
                }
                print(f"   -> too small male={n_male}, female={n_female}, last={n_last}, skip writing")
                continue
            out_file.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")
            report["ok"][iso2] = {
                "label": label,
                "qid": qid,
                "counts": {"male_first": n_male, "female_first": n_female, "last": n_last},
                "languages_used": pool.get("languages_used", []),
            }
            print(f"   -> OK male={n_male} female={n_female} last={n_last} langs={pool.get('languages_used')}")
        except Exception as e:
            report["errors"][iso2] = {"label": label, "qid": qid, "error": str(e)}
            print(f"   -> ERROR {e}")
    report_path = out_dir / "_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone.\nReport: {report_path}")
    print(f"OK: {len(report['ok'])} | skipped_small: {len(report['skipped_small'])} | errors: {len(report['errors'])}")
if __name__ == "__main__":
    main()