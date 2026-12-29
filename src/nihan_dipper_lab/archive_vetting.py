"""Gate 7 Archive & Novelty Vetting client (Skydex recursive tree, SIMBAD, VSX, NED, HEASARC, arXiv, Zenodo)."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

SKYDEX_TREE_URL = "https://api.github.com/repos/macrogrants/skydex/git/trees/main?recursive=1"
SIMBAD_TAP_URLS = (
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
)
VIZIER_CFA_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
NED_TAP_URL = "https://ned.ipac.caltech.edu/tap/sync"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ZENODO_API_URL = "https://zenodo.org/api/records"


def fetch_skydex_recursive_index(cache_path: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch and cache the full recursive findings/ tree of macrogrants/skydex."""
    if cache_path and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    hdrs = {"User-Agent": "nihan-dipper-lab/0.1", "Accept": "application/vnd.github+json"}
    tok = os.environ.get("GITHUB_TOKEN", "")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    try:
        req = urllib.request.Request(SKYDEX_TREE_URL, headers=hdrs)
        with urllib.request.urlopen(req, timeout=25) as r:
            tree = json.loads(r.read().decode("utf-8"))
        paths = [
            it["path"]
            for it in tree.get("tree", [])
            if it.get("path", "").startswith("findings/") and it.get("type") == "blob"
        ]
        out = {"status": "ok", "n_files": len(paths), "paths": paths}
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out
    except Exception as exc:
        return {"status": "unavailable", "n_files": 0, "paths": [], "error": str(exc)}


def query_simbad_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    """Query SIMBAD multi-mirror TAP within radius_arcsec."""
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 main_id, otype_txt, ra, dec FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f})) = 1"
    )
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    ).encode("utf-8")
    last_err = ""
    for url in SIMBAD_TAP_URLS:
        try:
            req = urllib.request.Request(url, data=payload, headers={"User-Agent": "nihan-dipper-lab/0.1"})
            with urllib.request.urlopen(req, timeout=15) as r:
                res = json.loads(r.read().decode("utf-8"))
            rows = res.get("data") or []
            if rows:
                return {
                    "status": "ok",
                    "hit": True,
                    "main_id": str(rows[0][0]),
                    "otype": str(rows[0][1] or ""),
                    "matches": [{"main_id": str(rw[0]), "otype": str(rw[1] or "")} for rw in rows],
                }
            return {"status": "ok", "hit": False, "matches": []}
        except Exception as exc:
            last_err = str(exc)
    return {"status": "unavailable", "hit": None, "matches": [], "error": last_err}


def query_vsx_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 8.0) -> Dict[str, Any]:
    """Query AAVSO VSX via VizieR CfA mirror."""
    params = urllib.parse.urlencode(
        {
            "-source": "B/vsx/vsx",
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out.max": "5",
            "-out.form": "Tab-Separated-Values",
        }
    )
    try:
        req = urllib.request.Request(
            f"{VIZIER_CFA_URL}?{params}", headers={"User-Agent": "nihan-dipper-lab/0.1"}
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        if "STDB_ERR" in txt or "Postgres connect error" in txt:
            return {"status": "unavailable", "hit": None, "matches": []}
        lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
        if len(lines) >= 3:
            headers = [h.strip() for h in lines[0].split("\t")]
            rows = [dict(zip(headers, [c.strip() for c in ln.split("\t")])) for ln in lines[2:] if len(ln.split("\t")) == len(headers)]
            return {"status": "ok", "hit": len(rows) > 0, "matches": rows}
        return {"status": "ok", "hit": False, "matches": []}
    except Exception as exc:
        return {"status": "unavailable", "hit": None, "matches": [], "error": str(exc)}


def query_arxiv_and_zenodo(source_id: int) -> Dict[str, Any]:
    """Check arXiv and Zenodo APIs for exact Gaia DR4 source_id mentions."""
    sid_str = str(int(source_id))
    out: Dict[str, Any] = {}
    # arXiv
    try:
        url = f"{ARXIV_API_URL}?" + urllib.parse.urlencode({"search_query": f'all:"{sid_str}"', "max_results": 5})
        with urllib.request.urlopen(urllib.request.Request(url), timeout=15) as r:
            root = ET.fromstring(r.read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = [
            {"id": (e.findtext("a:id", "", ns) or "").strip(), "title": " ".join((e.findtext("a:title", "", ns) or "").split())}
            for e in root.findall("a:entry", ns)
        ]
        out["arxiv"] = {"status": "ok", "n_hits": len(entries), "entries": entries}
    except Exception as exc:
        out["arxiv"] = {"status": "unavailable", "n_hits": None, "error": str(exc)}

    # Zenodo
    try:
        url = f"{ZENODO_API_URL}?" + urllib.parse.urlencode({"q": f'"{sid_str}"', "size": 5})
        req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode("utf-8"))
        hits = j.get("hits", {}).get("hits", [])
        out["zenodo"] = {
            "status": "ok",
            "n_hits": len(hits),
            "entries": [{"id": h.get("id"), "title": h.get("metadata", {}).get("title", "")} for h in hits],
        }
    except Exception as exc:
        out["zenodo"] = {"status": "unavailable", "n_hits": None, "error": str(exc)}
    return out
