from __future__ import annotations

from rocketship.seed_dataset import ensure_seed_dataset


if __name__ == "__main__":
    result = ensure_seed_dataset()
    print(f"Rocketship seed dataset ready: {result['total']} tracks")
