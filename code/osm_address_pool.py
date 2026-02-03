# code/osm_address_pool.py
import json
import random
import time
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from OSMPythonTools.overpass import Overpass

GER_BBOX = (47.27, 5.87, 55.06, 15.04)

def _fix_mojibake(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    return (
        s.replace("StraÃŸe", "Straße")
        .replace("GroÃŸ", "Groß")
        .replace("Ã¶", "ö")
        .replace("Ã¼", "ü")
        .replace("Ã¤", "ä")
        .replace("ÃŸ", "ß")
    )

def normalize_osm_housenumber(hn: str) -> str:
    s = str(hn or "").strip()
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    if ";" in s:
        s = s.split(";", 1)[0].strip()
    s = s.replace(" / ", "/").replace("/ ", "/").replace(" /", "/")
    return s

def _split_bbox(bbox: Tuple[float, float, float, float], rows: int, cols: int):
    south, west, north, east = bbox
    lat_step = (north - south) / rows
    lon_step = (east - west) / cols
    tiles = []
    for r in range(rows):
        for c in range(cols):
            s = south + r * lat_step
            w = west + c * lon_step
            n = south + (r + 1) * lat_step
            e = west + (c + 1) * lon_step
            tiles.append((s, w, n, e))
    random.shuffle(tiles)
    return tiles

def _build_query(s: float, w: float, n: float, e: float, out_limit: int) -> str:
    return f"""
(
  node["addr:housenumber"]["addr:street"]["addr:postcode"]["addr:city"]({s},{w},{n},{e});
  way ["addr:housenumber"]["addr:street"]["addr:postcode"]["addr:city"]({s},{w},{n},{e});
);
out tags {int(out_limit)};
"""

def _overpass_query_addresses(
    overpass: Overpass,
    bbox: Tuple[float, float, float, float],
    timeout: int = 60,
    out_limit: int = 1000,
    retries: int = 4,
    base_sleep: float = 1.0,
) -> List[Dict]:
    s, w, n, e = bbox
    q = _build_query(s, w, n, e, out_limit=out_limit)

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            res = overpass.query(q, timeout=int(timeout)).toJSON()
            return res.get("elements", []) or []
        except Exception as e:
            last_err = e
            sleep_for = base_sleep * (2 ** (attempt - 1)) + random.random()
            print(f"[overpass retry {attempt}/{retries}] failed: {e}  (sleep {sleep_for:.1f}s)")
            time.sleep(sleep_for)

    raise last_err if last_err else RuntimeError("Overpass failed with unknown error")

def build_pool(
    n: int = 8000,
    out_path: str = "data/osm_address_pool_de.json",
    seed: int = 42,
    rows: int = 6,
    cols: int = 6,
    per_tile_cap: int = 800,
    overpass_timeout: int = 60,
    out_limit: int = 1500,
    sleep_s: float = 1.0,
):
    random.seed(seed)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pool: List[Dict[str, str]] = []
    seen = set()

    if out_file.exists():
        try:
            pool = json.loads(out_file.read_text(encoding="utf-8"))
            if not isinstance(pool, list):
                pool = []
        except Exception:
            pool = []

        for r in pool:
            if not isinstance(r, dict):
                continue
            key = (r.get("street"), r.get("housenumber"), r.get("zip_code"), r.get("city"))
            if all(key):
                seen.add(key)

        print(f"Resume: already have {len(pool)} addresses in {out_path}")
        if len(pool) >= n:
            out_file.write_text(json.dumps(pool[:n], ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\nSaved {n} addresses → {out_path}")
            return

    overpass = Overpass()
    tiles = _split_bbox(GER_BBOX, rows=rows, cols=cols)

    for i, tile in enumerate(tiles, start=1):
        if len(pool) >= n:
            break

        try:
            elems = _overpass_query_addresses(
                overpass,
                tile,
                timeout=overpass_timeout,
                out_limit=out_limit,
                retries=4,
                base_sleep=1.0,
            )
        except Exception as e:
            print(f"[tile {i}/{len(tiles)}] FAILED permanently: {e}")
            time.sleep(sleep_s)
            continue

        random.shuffle(elems)
        if per_tile_cap > 0:
            elems = elems[:per_tile_cap]

        added = 0
        for el in elems:
            tags = el.get("tags", {}) or {}

            street = _fix_mojibake(tags.get("addr:street"))
            housenumber = normalize_osm_housenumber(_fix_mojibake(tags.get("addr:housenumber")))
            zipcode = _fix_mojibake(tags.get("addr:postcode"))
            city = _fix_mojibake(tags.get("addr:city"))

            if not (street and housenumber and zipcode and city):
                continue

            key = (street, housenumber, zipcode, city)
            if key in seen:
                continue
            seen.add(key)

            pool.append(
                {
                    "street": street,
                    "housenumber": housenumber,
                    "zip_code": zipcode,
                    "city": city,
                    "country": "Deutschland",
                }
            )
            added += 1

            if len(pool) >= n:
                break

        print(f"[tile {i}/{len(tiles)}] +{added}  total={len(pool)}")
        out_file.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")

        time.sleep(sleep_s)
    pool = pool[:n]
    out_file.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(pool)} addresses → {out_path}")

if __name__ == "__main__":
    build_pool(n=8000, out_path="data/osm_address_pool_de.json")
