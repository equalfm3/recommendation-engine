"""Generate synthetic rating and session data for demos.

Creates a small MovieLens-like dataset with explicit ratings and
implicit session logs for testing all recommendation models.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np


def generate_ratings(
    num_users: int = 200,
    num_items: int = 500,
    num_ratings: int = 5000,
    seed: int = 42,
) -> List[Tuple[int, int, float, float]]:
    """Generate synthetic user-item ratings.

    Creates ratings with latent structure: users and items have
    hidden preference vectors, and ratings are noisy dot products.

    Args:
        num_users: Number of users.
        num_items: Number of items.
        num_ratings: Total number of ratings to generate.
        seed: Random seed.

    Returns:
        List of (user_id, item_id, rating, timestamp) tuples.
    """
    rng = np.random.RandomState(seed)

    # Latent factors for structure
    k = 5
    user_factors = rng.randn(num_users, k)
    item_factors = rng.randn(num_items, k)

    ratings = []
    seen = set()
    base_time = 1_000_000_000.0

    while len(ratings) < num_ratings:
        u = rng.randint(0, num_users)
        i = rng.randint(0, num_items)
        if (u, i) in seen:
            continue
        seen.add((u, i))

        score = user_factors[u] @ item_factors[i] + rng.normal(0, 0.5)
        rating = np.clip(round(score + 3, 1), 1.0, 5.0)
        timestamp = base_time + len(ratings) * 100 + rng.exponential(50)
        ratings.append((u, i, rating, timestamp))

    return ratings


def generate_sessions(
    num_users: int = 100,
    num_items: int = 500,
    num_sessions: int = 500,
    seed: int = 42,
) -> List[Tuple[int, int, float]]:
    """Generate synthetic session click data.

    Args:
        num_users: Number of users.
        num_items: Number of items.
        num_sessions: Number of sessions to generate.
        seed: Random seed.

    Returns:
        List of (user_id, item_id, timestamp) tuples.
    """
    rng = np.random.RandomState(seed)
    events = []
    t = 0.0

    for _ in range(num_sessions):
        user = rng.randint(0, num_users)
        session_len = rng.randint(3, 15)
        t += rng.exponential(3600)  # gap between sessions

        for _ in range(session_len):
            item = rng.randint(0, num_items)
            events.append((user, item, t))
            t += rng.exponential(30)  # 30s between clicks

    return events


def main() -> None:
    """Generate and save all sample data files."""
    output_dir = Path(__file__).parent

    # Ratings
    ratings = generate_ratings()
    ratings_path = output_dir / "ratings.csv"
    with open(ratings_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "item_id", "rating", "timestamp"])
        writer.writerows(ratings)
    print(f"Generated {len(ratings)} ratings → {ratings_path}")

    # Sessions
    sessions = generate_sessions()
    sessions_path = output_dir / "sessions.csv"
    with open(sessions_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "item_id", "timestamp"])
        writer.writerows(sessions)
    print(f"Generated {len(sessions)} session events → {sessions_path}")

    # Metadata
    meta = {
        "num_users": 200,
        "num_items": 500,
        "num_ratings": len(ratings),
        "num_session_events": len(sessions),
        "rating_range": [1.0, 5.0],
    }
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata → {meta_path}")


if __name__ == "__main__":
    main()
