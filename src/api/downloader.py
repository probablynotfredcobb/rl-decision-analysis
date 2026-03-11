"""Ballchasing.com API client for downloading replays filtered by rank."""

import logging
import os
import time
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import BALLCHASING_BASE_URL, RANK_TIERS, REPLAYS_DIR, REPLAYS_PER_TIER

logger = logging.getLogger(__name__)

# Ballchasing API rate limits for replay file downloads are strict (2/s for patrons).
# We use conservative defaults to stay well under limits.
DEFAULT_LIST_DELAY = 0.5  # seconds between list-replays requests
DEFAULT_DOWNLOAD_DELAY = 1.0  # seconds between file download requests
MAX_PER_PAGE = 200  # API max results per request


def _get_api_key() -> str:
    """Read API key from BALLCHASING_TOKEN env var."""
    key = os.environ.get("BALLCHASING_TOKEN", "")
    if not key:
        raise RuntimeError(
            "BALLCHASING_TOKEN environment variable not set. "
            "Get a key at https://ballchasing.com → Upload → Create API key."
        )
    return key


def _headers() -> dict[str, str]:
    return {"Authorization": _get_api_key()}


def list_replays(
    min_rank: str,
    max_rank: str,
    count: int = MAX_PER_PAGE,
    playlist: str = "ranked-doubles",
    delay: float = DEFAULT_LIST_DELAY,
) -> list[dict]:
    """Fetch replay metadata from the API with rank filtering.

    Follows cursor-based pagination (``next`` field) until *count* replays
    are collected or no more pages remain.

    Returns a list of replay metadata dicts (each has at least ``id``).
    """
    collected: list[dict] = []
    params: dict = {
        "min-rank": min_rank,
        "max-rank": max_rank,
        "playlist": playlist,
        "count": min(count, MAX_PER_PAGE),
    }

    url: str | None = f"{BALLCHASING_BASE_URL}/replays"

    while url and len(collected) < count:
        resp = requests.get(url, headers=_headers(), params=params, timeout=30)

        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 5))
            logger.warning("Rate limited, sleeping %ds", retry_after)
            time.sleep(retry_after)
            continue

        resp.raise_for_status()
        data = resp.json()

        replays = data.get("list", [])
        collected.extend(replays)
        logger.info("Fetched %d replays (total: %d)", len(replays), len(collected))

        # Pagination: next is a full URL, so clear params for subsequent requests
        url = data.get("next")
        params = {}

        if url and len(collected) < count:
            time.sleep(delay)

    return collected[:count]


def download_replay(
    replay_id: str,
    dest_dir: Path,
) -> Path:
    """Download a single .replay file. Returns the path to the saved file."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{replay_id}.replay"

    if dest_path.exists():
        logger.debug("Already downloaded: %s", replay_id)
        return dest_path

    url = f"{BALLCHASING_BASE_URL}/replays/{replay_id}/file"
    resp = requests.get(url, headers=_headers(), timeout=60)

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", 5))
        logger.warning("Rate limited on download, sleeping %ds", retry_after)
        time.sleep(retry_after)
        resp = requests.get(url, headers=_headers(), timeout=60)

    resp.raise_for_status()

    dest_path.write_bytes(resp.content)
    logger.debug("Downloaded %s → %s", replay_id, dest_path)
    return dest_path


def download_tier(
    tier_name: str,
    count: int = REPLAYS_PER_TIER,
    playlist: str = "ranked-doubles",
    download_delay: float = DEFAULT_DOWNLOAD_DELAY,
) -> list[Path]:
    """List and download *count* replays for a given rank tier.

    Returns list of paths to downloaded .replay files.
    """
    if tier_name not in RANK_TIERS:
        raise ValueError(f"Unknown tier {tier_name!r}. Choose from: {list(RANK_TIERS)}")

    tier = RANK_TIERS[tier_name]
    dest_dir = REPLAYS_DIR / tier_name

    logger.info("Listing %d replays for tier=%s (%s)", count, tier_name, playlist)
    replays = list_replays(
        min_rank=tier["min-rank"],
        max_rank=tier["max-rank"],
        count=count,
        playlist=playlist,
    )

    logger.info("Downloading %d replays for tier=%s", len(replays), tier_name)
    paths: list[Path] = []
    for replay in tqdm(replays, desc=f"Downloading {tier_name}"):
        path = download_replay(replay["id"], dest_dir)
        paths.append(path)
        time.sleep(download_delay)

    return paths


def download_all_tiers(
    count_per_tier: int = REPLAYS_PER_TIER,
    playlist: str = "ranked-doubles",
) -> dict[str, list[Path]]:
    """Download replays for every rank tier defined in config.

    Returns ``{tier_name: [path, ...]}``.
    """
    results: dict[str, list[Path]] = {}
    for tier_name in RANK_TIERS:
        results[tier_name] = download_tier(
            tier_name, count=count_per_tier, playlist=playlist
        )
    return results


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Download Rocket League replays from ballchasing.com")
    parser.add_argument("--tier", choices=list(RANK_TIERS) + ["all"], default="all",
                        help="Rank tier to download (default: all)")
    parser.add_argument("--count", type=int, default=REPLAYS_PER_TIER,
                        help=f"Replays per tier (default: {REPLAYS_PER_TIER})")
    parser.add_argument("--playlist", default="ranked-doubles",
                        help="Playlist filter (default: ranked-doubles)")
    args = parser.parse_args()

    if args.tier == "all":
        download_all_tiers(count_per_tier=args.count, playlist=args.playlist)
    else:
        download_tier(args.tier, count=args.count, playlist=args.playlist)
