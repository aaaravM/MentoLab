import numpy as np
from pathlib import Path

from models.learner_rnn import LearnerFingerprintModel, TrainingBatch

def synthetic_sequences(batch: int, seq_len: int, input_size: int):
    base = np.random.rand(batch, seq_len, input_size)
    trends = np.linspace(0.1, 0.9, seq_len)
    base += trends.reshape(1, seq_len, 1)
    targets = base.mean(axis=1)
    targets = np.pad(targets, ((0, 0), (0, max(0, 16 - targets.shape[1]))))[:, :16]
    return base.astype(np.float32), targets.astype(np.float32)

def main():
    seq_len = 40
    input_size = 16
    batch_size = 128
    weights_path = Path("ml/learner_rnn_weights.pt")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model = LearnerFingerprintModel(
        input_size=input_size,
        sequence_length=seq_len,
        output_size=16,
        weights_path=weights_path,
    )
    sequences, targets = synthetic_sequences(batch_size, seq_len, input_size)
    batch = TrainingBatch(sequences=sequences, targets=targets)
    target_loss = 1e-3
    max_rounds = 60
    loss = float("inf")
    for round_idx in range(1, max_rounds + 1):
        loss = model.train_on_batch(batch, epochs=3)
        print(f"Round {round_idx:02d} • loss {loss:.6f}")
        if loss <= target_loss:
            break
    if loss <= target_loss:
        print(f"Target loss {target_loss:.4f} reached.")
    else:
        print(f"Finished {max_rounds} rounds without reaching {target_loss:.4f}. Final loss {loss:.6f}.")
    print(f"Weights saved to {weights_path.resolve()}")

if __name__ == "__main__":
    main()
