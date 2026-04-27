"""Session windowing and batching for sequential recommendation.

Handles the preprocessing pipeline for session-based models:
splitting click streams into sessions, creating input-target pairs
from sequences, and building session-parallel mini-batches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SessionEvent:
    """A single event within a session.

    Attributes:
        item_id: Item that was interacted with.
        timestamp: Unix timestamp of the event.
    """

    item_id: int
    timestamp: float = 0.0


@dataclass
class Session:
    """A sequence of events forming a user session.

    Attributes:
        session_id: Unique session identifier.
        events: Ordered list of events in the session.
    """

    session_id: int
    events: List[SessionEvent] = field(default_factory=list)

    @property
    def item_ids(self) -> List[int]:
        """Extract ordered item IDs from the session."""
        return [e.item_id for e in self.events]

    def __len__(self) -> int:
        return len(self.events)


def split_into_sessions(
    events: List[Tuple[int, int, float]],
    timeout: float = 1800.0,
) -> List[Session]:
    """Split a stream of events into sessions by time gap.

    A new session starts when the gap between consecutive events
    exceeds the timeout threshold (default 30 minutes).

    Args:
        events: List of (user_id, item_id, timestamp) tuples.
        timeout: Maximum gap in seconds before starting a new session.

    Returns:
        List of Session objects.
    """
    sorted_events = sorted(events, key=lambda x: (x[0], x[2]))

    sessions: List[Session] = []
    session_id = 0
    current_user = -1
    current_session: Optional[Session] = None
    last_time = 0.0

    for user_id, item_id, timestamp in sorted_events:
        if user_id != current_user or timestamp - last_time > timeout:
            if current_session and len(current_session) > 0:
                sessions.append(current_session)
            current_session = Session(session_id=session_id)
            session_id += 1
            current_user = user_id

        current_session.events.append(SessionEvent(item_id, timestamp))
        last_time = timestamp

    if current_session and len(current_session) > 0:
        sessions.append(current_session)

    return sessions


class SessionDataset(Dataset):
    """PyTorch dataset for session-based recommendation.

    Creates (input_sequence, target_item) pairs from sessions.
    Each position in a session generates one training example:
    input = items[0:t], target = items[t].

    Args:
        sessions: List of Session objects.
        max_len: Maximum input sequence length (truncate from left).
        num_items: Total number of items (for validation).
    """

    def __init__(
        self,
        sessions: List[Session],
        max_len: int = 50,
        num_items: int = 0,
    ) -> None:
        self.max_len = max_len
        self.num_items = num_items
        self.inputs: List[List[int]] = []
        self.targets: List[int] = []

        for session in sessions:
            items = session.item_ids
            if len(items) < 2:
                continue
            for t in range(1, len(items)):
                seq = items[max(0, t - max_len):t]
                self.inputs.append(seq)
                self.targets.append(items[t])

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single (input_sequence, target) pair.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (padded_input, target_item_id).
        """
        seq = self.inputs[idx]
        # Left-pad to max_len
        padded = [0] * (self.max_len - len(seq)) + seq
        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.long),
        )


def collate_sessions(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate function for DataLoader.

    Args:
        batch: List of (input, target) pairs.

    Returns:
        Batched (inputs, targets) tensors.
    """
    inputs = torch.stack([b[0] for b in batch])
    targets = torch.stack([b[1] for b in batch])
    return inputs, targets


if __name__ == "__main__":
    print("=== Session Dataset Demo ===\n")

    rng = np.random.RandomState(42)
    num_items = 100

    # Generate synthetic click stream
    events = []
    for user in range(20):
        t = float(rng.randint(0, 10000))
        for _ in range(rng.randint(3, 15)):
            item = rng.randint(0, num_items)
            events.append((user, item, t))
            t += rng.exponential(60)  # ~1 min between clicks

    sessions = split_into_sessions(events, timeout=1800)
    print(f"Generated {len(events)} events → {len(sessions)} sessions")
    print(f"Session lengths: {[len(s) for s in sessions[:10]]}...")

    dataset = SessionDataset(sessions, max_len=20, num_items=num_items)
    print(f"\nDataset size: {len(dataset)} training pairs")

    if len(dataset) > 0:
        inp, target = dataset[0]
        print(f"Sample input shape: {inp.shape}")
        print(f"Sample input: {inp.tolist()}")
        print(f"Sample target: {target.item()}")

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_sessions)
    for batch_inputs, batch_targets in loader:
        print(f"\nBatch input shape: {batch_inputs.shape}")
        print(f"Batch target shape: {batch_targets.shape}")
        break
