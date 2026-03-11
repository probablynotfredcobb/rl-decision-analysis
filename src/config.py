"""Project-wide configuration and constants."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPLAYS_DIR = DATA_DIR / "replays"
PROCESSED_DIR = DATA_DIR / "processed"

# Ballchasing API
BALLCHASING_BASE_URL = "https://ballchasing.com/api"

# Rank tiers for replay collection — maps to ballchasing API rank filter values.
# Each tier maps to the min-rank and max-rank query params.
RANK_TIERS = {
    "bronze": {"min-rank": "bronze-1", "max-rank": "bronze-3"},
    "silver": {"min-rank": "silver-1", "max-rank": "silver-3"},
    "gold": {"min-rank": "gold-1", "max-rank": "gold-3"},
    "platinum": {"min-rank": "platinum-1", "max-rank": "platinum-3"},
    "diamond": {"min-rank": "diamond-1", "max-rank": "diamond-3"},
    "champion": {"min-rank": "champion-1", "max-rank": "champion-3"},
}

# Download targets per rank tier
REPLAYS_PER_TIER = 200  # 200 × 6 tiers = 1200 total

# Decision EV value function
VALUES = {
    "goal": 1.0,
    "concede": -1.0,
    "retain_possession": 0.2,
    "lose_possession": -0.2,
}
