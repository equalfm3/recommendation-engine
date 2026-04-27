"""Training loop for session-based recommendation models.

Supports cross-entropy and BPR (Bayesian Personalized Ranking) losses.
BPR optimizes pairwise ranking — it only cares that the positive item
scores higher than a sampled negative, not about absolute scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .gru4rec import GRU4Rec, GRU4RecConfig
from .session_dataset import SessionDataset, collate_sessions


@dataclass
class TrainerConfig:
    """Configuration for the session model trainer.

    Attributes:
        lr: Learning rate.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        loss_type: 'ce' for cross-entropy, 'bpr' for BPR loss.
        weight_decay: L2 regularization.
        clip_grad: Maximum gradient norm (0 to disable).
        num_negatives: Number of negative samples for BPR.
    """

    lr: float = 1e-3
    epochs: int = 10
    batch_size: int = 64
    loss_type: str = "ce"
    weight_decay: float = 1e-5
    clip_grad: float = 5.0
    num_negatives: int = 1


def bpr_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
) -> torch.Tensor:
    """Bayesian Personalized Ranking loss.

    Optimizes the pairwise ranking: positive items should score
    higher than negative items.

    Args:
        positive_scores: Scores for positive (ground-truth) items.
        negative_scores: Scores for sampled negative items.

    Returns:
        Scalar BPR loss.
    """
    return -F.logsigmoid(positive_scores - negative_scores).mean()


class SessionTrainer:
    """Trainer for GRU4Rec session-based models.

    Handles the training loop, loss computation, gradient clipping,
    and epoch-level logging.

    Args:
        model: GRU4Rec model instance.
        config: TrainerConfig with training hyperparameters.
    """

    def __init__(
        self,
        model: GRU4Rec,
        config: Optional[TrainerConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or TrainerConfig()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    def train(
        self,
        dataset: SessionDataset,
        verbose: bool = False,
    ) -> List[float]:
        """Run the full training loop.

        Args:
            dataset: SessionDataset with training pairs.
            verbose: Print loss each epoch.

        Returns:
            List of average losses per epoch.
        """
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_sessions,
        )

        epoch_losses: List[float] = []

        for epoch in range(self.config.epochs):
            self.model.train()
            total_loss = 0.0
            n_batches = 0

            for inputs, targets in loader:
                loss = self._train_step(inputs, targets)
                total_loss += loss
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            epoch_losses.append(avg_loss)

            if verbose:
                print(f"  Epoch {epoch + 1}/{self.config.epochs}: "
                      f"loss = {avg_loss:.4f}")

        return epoch_losses

    def _train_step(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> float:
        """Execute a single training step.

        Args:
            inputs: (batch_size, seq_len) input sequences.
            targets: (batch_size,) target item IDs.

        Returns:
            Scalar loss value.
        """
        self.optimizer.zero_grad()

        logits, _ = self.model(inputs)  # (B, num_items)

        if self.config.loss_type == "bpr":
            loss = self._compute_bpr_loss(logits, targets)
        else:
            loss = F.cross_entropy(logits, targets)

        loss.backward()

        if self.config.clip_grad > 0:
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.clip_grad
            )

        self.optimizer.step()
        return loss.item()

    def _compute_bpr_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute BPR loss with negative sampling.

        Args:
            logits: (batch_size, num_items) predicted scores.
            targets: (batch_size,) positive item indices.

        Returns:
            BPR loss tensor.
        """
        batch_size = logits.size(0)
        num_items = logits.size(1)

        # Positive scores
        pos_scores = logits.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Sample negatives
        neg_items = torch.randint(
            0, num_items, (batch_size, self.config.num_negatives),
            device=logits.device,
        )
        neg_scores = logits.gather(1, neg_items).mean(dim=1)

        return bpr_loss(pos_scores, neg_scores)


if __name__ == "__main__":
    print("=== Session Trainer Demo ===\n")

    from .session_dataset import Session, SessionEvent, split_into_sessions

    rng = np.random.RandomState(42)
    num_items = 200

    # Generate synthetic sessions
    events = []
    for user in range(50):
        t = float(rng.randint(0, 10000))
        for _ in range(rng.randint(3, 12)):
            events.append((user, rng.randint(0, num_items), t))
            t += rng.exponential(60)

    sessions = split_into_sessions(events, timeout=1800)
    dataset = SessionDataset(sessions, max_len=20, num_items=num_items)
    print(f"Sessions: {len(sessions)}, Training pairs: {len(dataset)}")

    # Train with cross-entropy
    config = GRU4RecConfig(num_items=num_items, embedding_dim=32, hidden_dim=64)
    model = GRU4Rec(config)

    trainer_config = TrainerConfig(epochs=5, batch_size=32, loss_type="ce")
    trainer = SessionTrainer(model, trainer_config)

    print("\nTraining with cross-entropy loss:")
    losses_ce = trainer.train(dataset, verbose=True)

    # Train with BPR
    model_bpr = GRU4Rec(config)
    trainer_bpr = SessionTrainer(
        model_bpr, TrainerConfig(epochs=5, batch_size=32, loss_type="bpr")
    )

    print("\nTraining with BPR loss:")
    losses_bpr = trainer_bpr.train(dataset, verbose=True)

    # Inference
    session = [10, 25, 42]
    recs = model.predict_next(session, k=5)
    print(f"\nSession: {session}")
    print("Top-5 predictions (CE model):")
    for item_id, score in recs:
        print(f"  Item {item_id:4d}: {score:.4f}")
