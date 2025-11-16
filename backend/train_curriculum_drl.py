import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from models.curriculum_drl import TrackLibrary


POLICY_PATH = Path("ml/curriculum_drl_policy.json")


def simulate_episode(track_ids: list[str]) -> dict:
    fingerprint = np.random.rand(len(track_ids))
    mastery = np.random.rand(len(track_ids))
    signal = float(np.dot(fingerprint, mastery) / len(track_ids))
    chosen_track = track_ids[int(np.argmax(fingerprint))]
    reward = float(np.clip(signal + np.random.normal(0, 0.05), 0.0, 1.0))
    return {"track": chosen_track, "reward": reward}


def main():
    library = TrackLibrary()
    tracks = [track.id for track in library.all()]
    print("Simulating curriculum policy updates...")
    rewards = []
    per_track = {track_id: [] for track_id in tracks}
    start = perf_counter()
    for episode in range(50):
        result = simulate_episode(tracks)
        rewards.append(result["reward"])
        per_track[result["track"]].append(result["reward"])
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}: mean reward {mean(rewards[-10:]):.3f}")
    duration = perf_counter() - start
    policy = {
        "episodes": len(rewards),
        "overall_mean_reward": mean(rewards),
        "per_track_mean_reward": {track: (mean(values) if values else 0.0) for track, values in per_track.items()},
        "duration_seconds": duration,
    }
    POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(POLICY_PATH, "w", encoding="utf-8") as fh:
        json.dump(policy, fh, indent=2)
    print(f"Policy snapshot saved to {POLICY_PATH}")


if __name__ == "__main__":
    main()
