import numpy as np
from pathlib import Path

from models.curriculum_drl import TrackLibrary, NextTrackPredictor


def main():
    library = TrackLibrary()
    weights_path = Path("ml/next_track_weights.json")
    predictor = NextTrackPredictor(library, weights_path=weights_path)
    metrics = {
        "code_accuracy": 0.7,
        "math_reasoning": 0.6,
        "retrieval_reasoning": 0.5,
        "planning": 0.4,
        "theory_depth": 0.8,
    }
    print("Evaluating next-track suggestions based on synthetic metrics...")
    for current in [track.id for track in library.all()[:5]]:
        suggestion = predictor.suggest(current, metrics)
        print(f"Current track: {current} -> Suggested: {suggestion['suggested_track']} ({suggestion['reason']})")
        noisy_metrics = {key: min(1.0, max(0.0, value + float(np.random.uniform(-0.05, 0.05)))) for key, value in metrics.items()}
        predictor.adaptive_update(noisy_metrics)
    predictor.save()
    print(f"Updated weights persisted to {weights_path}")


if __name__ == "__main__":
    main()
