#!/usr/bin/env python3
"""Télécharge les jeux de données de la Phase 2 (sans dépendance externe).

  python scripts/download_data.py            # FreshRetailNet-50K + FoodKeeper
  python scripts/download_data.py --only foodkeeper
  python scripts/download_data.py --only freshretailnet

Sources :
  - FreshRetailNet-50K (Hugging Face, CC BY 4.0) : data/train.parquet et data/eval.parquet
  - USDA FoodKeeper (domaine public, CC0)        : foodkeeper.json
"""
import argparse
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data"
FILES = {
    "freshretailnet": [
        (f"{HF}/train.parquet", "data/raw/freshretailnet/train.parquet"),
        (f"{HF}/eval.parquet", "data/raw/freshretailnet/eval.parquet"),
    ],
    "foodkeeper": [
        # URL officielle du jeu de données FSIS (cf. data.gov, "FoodKeeper Data - English")
        ("https://www.fsis.usda.gov/shared/data/EN/foodkeeper.json", "data/raw/foodkeeper/foodkeeper.json"),
    ],
}


def download(url: str, dest: str) -> None:
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        print(f"[skip] {dest} existe déjà ({path.stat().st_size/1e6:.1f} Mo)")
        return
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (FreshFlow student project)"})
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done/1e6:8.1f} / {total/1e6:.1f} Mo", end="", flush=True)
    tmp.rename(path)
    print(f"\n[ok  ] {dest} ({path.stat().st_size/1e6:.1f} Mo)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(FILES), help="ne télécharger qu'un jeu de données")
    args = ap.parse_args()
    failed = 0
    for name, items in FILES.items():
        if args.only and args.only != name:
            continue
        for url, dest in items:
            try:
                download(url, dest)
            except Exception as e:  # réseau, 404, etc.
                failed += 1
                print(f"[FAIL] {url}\n       {e}", file=sys.stderr)
    if failed:
        print("\nCertains téléchargements ont échoué : téléchargez-les à la main et placez-les "
              "au chemin indiqué (voir docs/DATA_CATALOG.md).", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
