from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.ingestion import download_and_merge_records
from app.quran_data import QuranRepository


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and build local Qur'an corpus.")
    parser.add_argument(
        "--write-seed",
        action="store_true",
        help="Also write data/quran_seed.json for fully offline startup.",
    )
    args = parser.parse_args()

    settings = get_settings()
    repo = QuranRepository(settings.db_path)
    records = download_and_merge_records(translator=settings.translator)
    repo.rebuild_from_records(records)
    print(f"Built SQLite corpus at: {settings.db_path} ({len(records)} verses)")

    if args.write_seed:
        seed_path = Path(settings.data_dir) / "quran_seed.json"
        seed_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote offline seed file: {seed_path}")


if __name__ == "__main__":
    main()
