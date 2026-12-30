"""The two trackers that are compared. Both see one live step and one reference window at a time."""

import torch
from torch import nn

from tracker.data import HALF, NOTES, RATE, WINDOW, Batch


class Tracker(nn.Module):
    """
    At each step the LSTM gets the window as [look] presents it, and how far the window moved since
    the previous step. It answers with a score for every place in the window, and a speed.
    """

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(inputs + 1, hidden, batch_first=True)
        self.place = nn.Linear(hidden, WINDOW)
        self.log_speed = nn.Linear(hidden, 1)

    def prepare(self, live: torch.Tensor, reference: torch.Tensor):
        """Work that does not depend on where the window is."""
        raise NotImplementedError

    def look(self, prepared, steps: slice, centres: torch.Tensor) -> torch.Tensor:
        """What the LSTM sees at [steps] with the window at [centres] (batch x steps)."""
        raise NotImplementedError

    def scores(self, seen: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.place(memory)

    def run(self, prepared, steps: slice, centres: torch.Tensor, moved: torch.Tensor, state=None):
        seen = self.look(prepared, steps, centres)
        # Moving along at normal speed is one step.
        memory, state = self.lstm(torch.cat([seen, (moved[..., None] - 1) / 4], dim=-1), state)
        return self.scores(seen, memory), self.log_speed(memory)[..., 0], state

    def forward(self, batch: Batch, centres: torch.Tensor):
        """Scores and speeds for a whole passage, with the windows at the given [centres]."""
        moved = torch.diff(centres, dim=1, prepend=centres[:, :1] - 1).float()
        scores, log_speed, _ = self.run(self.prepare(batch.live, batch.reference), slice(None), centres, moved)
        return scores, log_speed

    @torch.no_grad()
    def follow(self, live: torch.Tensor, reference: torch.Tensor, start: torch.Tensor):
        """Follows as in a concert: each window is placed by the tracker's own previous estimate.

        Returns the positions, the speeds, and the centres of the windows."""
        prepared = self.prepare(live, reference)
        centre = start.round().long()
        moved = torch.ones(len(centre))
        state = None
        positions, speeds, centres = [], [], []
        for step in range(live.shape[1]):
            scores, log_speed, state = self.run(prepared, slice(step, step + 1), centre[:, None], moved[:, None], state)
            speed = log_speed[:, 0].exp()
            position = centre + offsets(scores[:, 0])
            positions.append(position)
            speeds.append(speed)
            centres.append(centre)
            following = (position + speed).round().long().clamp(0, reference.shape[1] - 1)
            moved = (following - centre).float()
            centre = following
        return torch.stack(positions, 1), torch.stack(speeds, 1), torch.stack(centres, 1)


def offsets(scores: torch.Tensor) -> torch.Tensor:
    """The most likely place relative to the centre, in steps, averaged over its close neighbours."""
    near = scores.argmax(dim=-1, keepdim=True) + torch.arange(-2, 3)
    outside = (near < 0) | (near >= WINDOW)
    weights = scores.gather(-1, near.clamp(0, WINDOW - 1)).masked_fill(outside, -torch.inf).softmax(dim=-1)
    return (weights * near).sum(dim=-1) - HALF


def windows(values: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """Cuts windows out of the second dimension of [values], with zeros beyond its ends.

    values: batch x reference steps x ..., centres: batch x steps. Result: batch x steps x WINDOW x ..."""
    index = centres[..., None] + torch.arange(-HALF, HALF + 1)
    inside = (index >= 0) & (index < values.shape[1])
    rows = torch.arange(len(values))[:, None, None]
    found = values[rows, index.clamp(0, values.shape[1] - 1)]
    return found * inside.reshape(inside.shape + (1,) * (found.dim() - 3))


class Direct(Tracker):
    """The LSTM gets the live spectrum and all spectra of the window as they are."""

    def __init__(self, hidden: int = 128):
        super().__init__(2 * NOTES + WINDOW * NOTES, hidden)

    def prepare(self, live, reference):
        return live.flatten(2), reference[:, :, 0]

    def look(self, prepared, steps, centres):
        live, reference = prepared
        return torch.cat([live[:, steps], windows(reference, centres).flatten(2)], dim=-1)


class Comparing(Tracker):
    """The LSTM gets a curve that says how much each place in the window sounds like the live sound."""

    def __init__(self, hidden: int = 128, size: int = 32, context: int = 8):
        super().__init__(WINDOW, hidden)
        self.context = context
        self.listen = nn.Sequential(nn.Linear(2 * NOTES, 64), nn.ReLU())
        # Sees the last [context] steps, so that a sequence of notes counts and not just one chord.
        self.remember = nn.Conv1d(64, size, context)
        self.sharpen = nn.Sequential(nn.Conv1d(1, 8, 9, padding=4), nn.ReLU(), nn.Conv1d(8, 1, 9, padding=4))

    def encode(self, sound: torch.Tensor) -> torch.Tensor:
        heard = self.listen(sound.flatten(2)).transpose(1, 2)
        summary = self.remember(nn.functional.pad(heard, (self.context - 1, 0))).transpose(1, 2)
        return nn.functional.normalize(summary, dim=-1, eps=1e-3)

    def prepare(self, live, reference):
        return self.encode(live), self.encode(reference)

    def look(self, prepared, steps, centres):
        live, reference = prepared
        # Every live step against the whole reference passage, of which each window is a part.
        alike = live[:, steps] @ reference.transpose(1, 2)
        index = centres[..., None] + torch.arange(-HALF, HALF + 1)
        inside = (index >= 0) & (index < reference.shape[1])
        return alike.gather(2, index.clamp(0, reference.shape[1] - 1)) * inside

    def scores(self, seen, memory):
        sharpened = self.sharpen(seen.reshape(-1, 1, WINDOW)).reshape(seen.shape)
        return self.place(memory) + sharpened


MODELS = {"direct": Direct, "comparing": Comparing}


def loss(scores: torch.Tensor, log_speed: torch.Tensor, batch: Batch, centres: torch.Tensor):
    """Only counts steps that can be trusted and whose right place is inside the window."""
    offset = batch.position - centres
    counts = batch.trusted & (offset.abs() <= HALF)
    places = torch.arange(-HALF, HALF + 1)
    # One step of blur: the marks are not more exact than that.
    target = (-0.5 * (places - offset[..., None]) ** 2).softmax(dim=-1)
    place = -(target * scores.log_softmax(dim=-1)).sum(dim=-1)
    speed = (log_speed - batch.speed.clamp(0.2, 5).log()).abs()
    return ((place + speed) * counts).sum() / counts.sum().clamp(min=1)
