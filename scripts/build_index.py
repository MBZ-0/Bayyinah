from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.dense_retrieval import DenseRetriever
from app.quran_data import QuranRepository


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cached dense retrieval index for Qur'an verses.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cache matches corpus.")
    args = parser.parse_args()

    settings = get_settings()
    repo = QuranRepository(settings.db_path)
    repo.ensure_ready(auto_bootstrap_remote=settings.auto_bootstrap_remote, translator=settings.translator)

    retriever = DenseRetriever(repo=repo, settings=settings)
    retriever.ensure_index(force_rebuild=args.force)
    print(f"Dense index ready in: {settings.index_dir / 'dense'}")
    print(f"Embedding backend: {retriever.embedder_name}")
    print(f"Verses indexed: {repo.count_verses()}")


if __name__ == "__main__":
    main()
