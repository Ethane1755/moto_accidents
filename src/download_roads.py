"""OpenStreetMap road network (Geofabrik Taiwan extract, ODbL).

Downloads the daily Taiwan "free" shapefile bundle (~265 MB) once and keeps
only the road layer (gis_osm_roads_free_1.*) in data/raw/osm/. The extract
date is recorded in data/raw/osm/SOURCE.txt; re-running reuses the cached
layer, so results stay fixed until the folder is deleted.
"""
from __future__ import annotations

import zipfile

import requests

from config import RAW

URL = "https://download.geofabrik.de/asia/taiwan-latest-free.shp.zip"
OUT = RAW / "osm"
LAYER = "gis_osm_roads_free_1"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{LAYER}.shp").exists():
        print("[osm] road layer cached")
        return
    tmp = OUT / "taiwan-free.shp.zip"
    with requests.get(URL, stream=True, timeout=600,
                      headers={"User-Agent": "road-safety-research-script/1.0"}) as r:
        r.raise_for_status()
        final_url = r.url
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(tmp) as z:
        for n in z.namelist():
            if n.startswith(LAYER):
                z.extract(n, OUT)
    (OUT / "SOURCE.txt").write_text(f"{final_url}\n© OpenStreetMap contributors, ODbL\n")
    tmp.unlink()
    print(f"[osm] road layer ← {final_url}")


if __name__ == "__main__":
    main()
