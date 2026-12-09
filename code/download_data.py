"""Download the three public sources used in the paper.

  partd  CMS "Medicare Part D Prescribers - by Provider", data years 2018-2022 -> data/cms_partd/
  partb  CMS "Medicare Physician & Other Practitioners - by Provider", data years 2018-2022 -> data/partb/
  leie   HHS-OIG List of Excluded Individuals/Entities, UPDATED.csv -> data/leie/

* One file at a time, with a pause between files (data.cms.gov rate-limits and then answers with a small
  HTML "Deny" page and status 200).
* Resumes from a partial `.part` file when the server honours Range requests.
* Validates the first header column and the final size announced by the server; retries with back-off.
* Records size, SHA-256 and row count per file in <folder>/manifest.json. Compare them with data/README.md.

CMS file URLs come from https://data.cms.gov/data.json. CMS re-issues these files from time to time; if a URL
stops working, look up the same dataset title in data.json and pass the new link with --url.
The LEIE file is replaced every month, so a new download will not match the snapshot used in the paper.

Usage:
  python download_data.py --source partd [--years 2018 2019 ...]
  python download_data.py --source partb
  python download_data.py --source leie
"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from datetime import date

import pandas as pd

from common import DATA, get_logger

UA = "Mozilla/5.0 (research data download; contact via repository owner)"

SOURCES = {
    "partd": {
        "dir": DATA / "cms_partd",
        "file": "partd_by_provider_{year}.csv",
        "header": "Prscrbr_NPI",
        "urls": {
            2018: "https://data.cms.gov/sites/default/files/2026-08/a4b0ff0a-f869-4a51-9dce-59a5b018a609/mup_dpr_ry21_p04_v20_dy18_npi.csv",
            2019: "https://data.cms.gov/sites/default/files/2026-08/d4a0a871-5e6a-4180-8d89-82b56ff08175/mup_dpr_ry21_p04_v20_dy19_npi.csv",
            2020: "https://data.cms.gov/sites/default/files/2026-08/0df99eb3-9bfe-46ac-8dd0-c5e700781aae/mup_dpr_ry22_p04_v20_dy20_npi.csv",
            2021: "https://data.cms.gov/sites/default/files/2026-08/a8cb773f-4a79-42de-b7ad-83da254416bf/mup_dpr_ry23_p04_v20_dy21_npi.csv",
            2022: "https://data.cms.gov/sites/default/files/2026-08/0cdbfc0d-257d-4eb0-bcc8-71e5462ec320/mup_dpr_ry24_p04_v20_dy22_npi.csv",
        },
    },
    "partb": {
        "dir": DATA / "partb",
        "file": "partb_by_provider_{year}.csv",
        "header": "Rndrng_NPI",
        "urls": {
            2018: "https://data.cms.gov/sites/default/files/2025-11/57ea60f2-ef4b-46f2-8778-c7a50fab1737/MUP_PHY_R25_P07_V20_D18_Prov.csv",
            2019: "https://data.cms.gov/sites/default/files/2025-11/ac110c46-3429-4f3c-9348-56f0a5312cb8/MUP_PHY_R25_P07_V20_D19_Prov.csv",
            2020: "https://data.cms.gov/sites/default/files/2025-11/056e8c6b-7e39-4945-b9a4-52d0a1cbbb9a/MUP_PHY_R25_P07_V20_D20_Prov.csv",
            2021: "https://data.cms.gov/sites/default/files/2025-11/fc6ea9aa-12f0-4c2f-9909-6c8e06c961cf/MUP_PHY_R25_P07_V20_D21_Prov.csv",
            2022: "https://data.cms.gov/sites/default/files/2025-11/adcd20c5-4534-43cd-8dfa-881ebe7bacfd/MUP_PHY_R25_P07_V20_D22_Prov.csv",
        },
    },
    "leie": {
        "dir": DATA / "leie",
        "file": "UPDATED.csv",
        "header": "LASTNAME",
        "urls": {0: "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"},
    },
}


def _open(url, start=0, byte_range=None):
    h = {"User-Agent": UA}
    if byte_range is not None:
        h["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    elif start:
        h["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def server_size(url):
    """Total size from a 1-byte range request."""
    with _open(url, byte_range=(0, 0)) as r:
        cr = r.headers.get("Content-Range", "")
        m = re.search(r"/(\d+)$", cr)
        if m:
            return int(m.group(1))
        cl = r.headers.get("Content-Length")
        if r.status == 200 and cl and int(cl) > 1000:
            return int(cl)
    raise RuntimeError(f"cannot determine size (Content-Range={cr!r}); probably rate-limited")


def header_ok(first_bytes, header):
    line = first_bytes.decode("utf-8-sig", errors="replace").splitlines()[0] if first_bytes else ""
    return line.lstrip('"').startswith(header)


def file_header_ok(path, header):
    with open(path, "rb") as f:
        return header_ok(f.read(4096), header)


def fetch(dest, url, header, log):
    part = dest.with_suffix(".csv.part")
    total = server_size(url)
    log.info("%s: server size %d bytes", dest.name, total)
    if dest.exists() and dest.stat().st_size == total and file_header_ok(dest, header):
        log.info("%s: already complete", dest.name)
        return total
    if dest.exists():
        dest.unlink()  # wrong size or header: start over
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0
    if have < total:
        r = _open(url, start=have)
        if have and r.status != 206:
            log.info("%s: server ignored Range, restarting", dest.name)
            have = 0
        mode = "ab" if have else "wb"
        first = True
        with r, open(part, mode) as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                if first and have == 0:
                    if not header_ok(chunk, header):
                        raise RuntimeError(f"unexpected content (not the CSV header): {chunk[:80]!r}")
                    first = False
                f.write(chunk)
    size = part.stat().st_size
    if size != total:
        raise RuntimeError(f"size mismatch: have {size}, server {total} (partial kept for resume)")
    if not file_header_ok(part, header):
        part.unlink()
        raise RuntimeError("header check failed on completed file; partial deleted")
    part.replace(dest)
    log.info("%s: downloaded %d bytes", dest.name, size)
    return total


def sha256_and_rows(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    rows = 0
    for ch in pd.read_csv(path, usecols=[0], dtype=str, chunksize=500_000):
        rows += len(ch)
    return h.hexdigest(), rows


def main():
    ap = argparse.ArgumentParser(description="Download the public CMS and OIG files used in the paper.")
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--years", type=int, nargs="*", default=None, help="data years (CMS sources only)")
    ap.add_argument("--url", default=None, help="override the URL (only with a single year, or for leie)")
    ap.add_argument("--pause", type=float, default=45.0, help="seconds between files")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--backoff", type=float, default=30.0, help="first back-off in seconds (doubles, max 15 min)")
    a = ap.parse_args()

    src = SOURCES[a.source]
    years = sorted(src["urls"]) if a.source == "leie" or not a.years else a.years
    if a.url and len(years) != 1:
        ap.error("--url needs exactly one year")
    out_dir, manifest = src["dir"], src["dir"] / "manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"download_{a.source}", out_dir / f"download_{a.source}.log")
    man = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

    for i, y in enumerate(years):
        if i:
            time.sleep(a.pause)
        url = a.url or src["urls"][y]
        dest = out_dir / src["file"].format(year=y)
        for attempt in range(a.retries + 1):
            try:
                total = fetch(dest, url, src["header"], log)
                break
            except Exception as e:  # network error, Deny page, size mismatch
                wait = min(a.backoff * 2 ** attempt, 900)
                log.warning("%s: attempt %d failed (%s); waiting %.0fs", dest.name, attempt + 1, e, wait)
                if attempt == a.retries:
                    log.error("%s: giving up", dest.name)
                    raise
                time.sleep(wait)
        key = dest.name
        e = man.get(key, {})
        if e.get("size") != total or not e.get("sha256"):
            sha, rows = sha256_and_rows(dest)
            man[key] = {"url": url, "size": total, "sha256": sha, "rows": rows,
                        "downloaded": date.today().isoformat()}
            manifest.write_text(json.dumps(man, indent=1), encoding="utf-8")
            log.info("%s: sha256 %s rows %d", key, sha, rows)
    log.info("done")


if __name__ == "__main__":
    main()
