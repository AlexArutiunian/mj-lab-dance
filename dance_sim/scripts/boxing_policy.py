"""Small Torch actor loader shared by the two-robot boxing tools."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class Actor:
  def __init__(self, checkpoint: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    self.mean = state["obs_normalizer._mean"].float().reshape(-1)
    self.std = state["obs_normalizer._std"].float().reshape(-1)
    self.layers = [
      (state[f"mlp.{i}.weight"].float(), state[f"mlp.{i}.bias"].float())
      for i in (0, 2, 4, 6)
    ]

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = (torch.from_numpy(obs).float() - self.mean) / (self.std + 1e-8)
    for i, (weight, bias) in enumerate(self.layers):
      x = F.linear(x, weight, bias)
      if i + 1 < len(self.layers):
        x = F.elu(x)
    return x.detach().numpy().reshape(-1)
