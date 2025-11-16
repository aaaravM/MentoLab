from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class TemporalAttention(nn.Module):
    """Attention pooling over bidirectional LSTM outputs."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.query = nn.Linear(hidden_size, hidden_size // 2)
        self.score = nn.Linear(hidden_size // 2, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(torch.tanh(self.query(hidden))), dim=1)
        return torch.sum(weights * hidden, dim=1)


class LearnerEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, output_size: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        self.attn = TemporalAttention(hidden_size * 2)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Tanh(),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(sequence)
        pooled = self.attn(outputs)
        return self.projection(pooled)


@dataclass
class TrainingBatch:
    sequences: np.ndarray
    targets: np.ndarray


class LearnerFingerprintModel:
    """Tiny Torch model that turns action sequences into learner fingerprints."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 40,
        output_size: int = 16,
        weights_path: str | Path | None = None,
        lr: float = 1e-3,
    ):
        self.sequence_length = sequence_length
        self.output_size = output_size
        self.model = LearnerEncoder(input_size, hidden_size=144, output_size=output_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_RNN_WEIGHTS

        if self.weights_path.exists():
            self._load()
        else:
            self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.model.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        if self.weights_path:
            self.save()

    def _load(self) -> None:
        payload = torch.load(self.weights_path, map_location="cpu")
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])

    def save(self) -> None:
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()},
            self.weights_path,
        )

    def _pad(self, sequence: Sequence[Sequence[float]]) -> np.ndarray:
        trimmed = list(sequence)[-self.sequence_length :]
        if len(trimmed) < self.sequence_length:
            pad = [
                [0.0] * self.model.lstm.input_size
                for _ in range(self.sequence_length - len(trimmed))
            ]
            trimmed = pad + trimmed
        return np.asarray(trimmed, dtype=np.float32)

    def fingerprint(self, action_sequence: List[List[float]]) -> np.ndarray:
        if not action_sequence:
            return np.zeros(self.output_size, dtype=np.float32)
        padded = self._pad(action_sequence)
        self.model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(padded).unsqueeze(0)
            embedding = self.model(tensor).squeeze(0).numpy()
        return embedding

    def train_on_batch(self, batch: TrainingBatch, epochs: int = 2) -> float:
        self.model.train()
        x = torch.as_tensor(batch.sequences, dtype=torch.float32)
        y = torch.as_tensor(batch.targets, dtype=torch.float32)
        loss_value = 0.0
        for _ in range(epochs):
            preds = self.model(x)
            loss = self.criterion(preds, y)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            self.optimizer.step()
            loss_value = float(loss.item())
        self.save()
        return loss_value
DEFAULT_RNN_WEIGHTS = Path("ml/learner_rnn_weights.pt")
