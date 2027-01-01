"""Soft DTW, or: how likely the soloist is at every place, given all sound so far.

Where live DTW keeps the cheapest path to every place, this adds up the likelihood of all paths. That can
be differentiated, so the fingerprints and the costs are learned for exactly the way in which they are used."""

import torch
from torch import nn

from tracker.kinds.listening import CONTEXT, Listener
from tracker.model import FASTEST

LEAST = 1e-30
"""No place becomes less likely than this, as it could never become likely again. Much more than this, such as
1e-12, adds up over all places of a piece, and the tracker jumps to passages that sound the same."""


class SoftPath(nn.Module):
    finer = 1
    context = CONTEXT

    def __init__(self):
        super().__init__()
        self.listener = Listener()
        # Learned in place of DTW's costs: how likely 0, 1, 2 and 3 places forward are, and how much alikeness counts.
        self.moves = nn.Parameter(torch.tensor([0.25, 0.5, 0.2, 0.05]).log())
        self.sharpness = nn.Parameter(torch.tensor(2.0))

    def step(self, likely: torch.Tensor, alike: torch.Tensor, resting: torch.Tensor | None = None) -> torch.Tensor:
        """batch x places, before and after one step. Places that are [resting] can be passed at any speed."""
        moves = self.moves.softmax(0)
        options = [nn.functional.pad(likely, (m, 0))[:, : likely.shape[1]] for m in range(FASTEST + 1)]
        arrived = sum(moves[m] * options[m] for m in range(FASTEST + 1))
        if resting is not None:
            arrived = torch.where(resting, torch.stack(options).amax(0), arrived)
        fits = (self.sharpness.exp() * (alike - alike.amax(dim=1, keepdim=True))).exp()
        likely = (arrived + LEAST) * fits
        return likely / likely.sum(dim=1, keepdim=True)

    def forward(self, live, reference, start, error: float = 40):
        """How likely every place is at every step: batch x steps x places. Starts within [error] places of [start]."""
        heard, known = self.listener(live), self.listener(reference)
        likely = ((torch.arange(reference.shape[1]) - start[:, None]).abs() <= error).float()
        likely = likely / likely.sum(dim=1, keepdim=True)
        found = []
        for step in range(live.shape[1]):
            likely = self.step(likely, (heard[:, step, None] @ known.transpose(1, 2))[:, 0])
            found.append(likely)
        return torch.stack(found, 1)

    def loss(self, live, reference, position, speed, trusted, start):
        return path_loss(self(live, reference, start), position, trusted)


def place_of(likely: torch.Tensor, reach: int = 3) -> torch.Tensor:
    """The most likely place, averaged over its neighbours. likely: ... x places."""
    near = likely.argmax(dim=-1, keepdim=True) + torch.arange(-reach, reach + 1)
    inside = (near >= 0) & (near < likely.shape[-1])
    weights = likely.gather(-1, near.clamp(0, likely.shape[-1] - 1)) * inside
    return (weights * near).sum(-1) / weights.sum(-1)


def path_loss(likely: torch.Tensor, position: torch.Tensor, trusted: torch.Tensor, blur: float = 1.0) -> torch.Tensor:
    """How unlikely the right places were found. A wrong mark cannot cost more than some limit."""
    places = torch.arange(likely.shape[-1])
    target = (-0.5 * ((places - position[..., None]) / blur) ** 2).softmax(-1)
    right = (likely * target).sum(-1) / target.amax(-1)
    return (-(right + 1e-5).log() * trusted).sum() / trusted.sum().clamp(min=1)
