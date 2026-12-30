"""The two trackers that are compared. Both see one live step and one reference window at a time."""

import math

import torch
from torch import nn

from tracker.data import HALF, NOTES, RATE, WINDOW, Batch


FASTEST = 3
"""The window moves at most this many reference steps per live step."""


def advance(centre: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """The next centre of the window: as close to [wanted] as it may go, and never backwards.

    Without this rule a tracker in doubt can walk back through the piece until the right place is
    out of sight. Estimates may still lie anywhere in the window, also before its centre."""
    return centre + (wanted.round().long() - centre).clamp(0, FASTEST)


SEARCH_STEP = 4
LISTEN_BACK = 8 * RATE
"""Finding the place again compares this much of the latest live sound..."""
SEARCH_BACK, SEARCH_AHEAD = 10 * RATE, 30 * RATE
"""...with all places from this far before the window's centre to this far after it..."""
CLEARLY_BETTER = 0.25
"""...and only jumps if one of them is this much more alike than where the tracker has been.
With 0.15 it sometimes jumped to another passage that sounds the same."""


def best_place(heard: torch.Tensor, reference: torch.Tensor, centres: torch.Tensor):
    """Where in the reference the latest live sound fits best, if played there at some steady tempo.

    heard: batch x moments x size, the live fingerprints of now, 0.2 s ago, 0.4 s ago and so on.
    Returns the places, and how much they are alike."""
    alike = heard @ reference.transpose(1, 2)
    ago = torch.arange(heard.shape[1]) * SEARCH_STEP
    tempos = torch.logspace(math.log2(0.6), math.log2(1.6), 7, base=2)
    ends = centres[:, None] + torch.arange(-SEARCH_BACK, SEARCH_AHEAD + 1, 2)
    places = ends[..., None, None] - (ago * tempos[:, None]).round().long()
    inside = (places >= 0) & (places < reference.shape[1])
    batch = torch.arange(len(heard))[:, None, None, None]
    moments = torch.arange(heard.shape[1])
    found = alike[batch, moments, places.clamp(0, reference.shape[1] - 1)] * inside
    best = found.mean(dim=-1).amax(dim=-1).max(dim=1)
    return ends[torch.arange(len(heard)), best.indices], best.values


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

    def fingerprints(self, prepared):
        """What finding the place again compares: live and reference, or None if this tracker cannot do it."""
        return None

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
    def follow(self, live: torch.Tensor, reference: torch.Tensor, start: torch.Tensor, refind: bool = True):
        """Follows as in a concert: each window is placed by the tracker's own previous estimate.
        With [refind], it jumps when the sound of the last seconds clearly fits better somewhere nearby.

        Returns the positions, the speeds, and the centres of the windows."""
        prepared = self.prepare(live, reference)
        centre = start.round().long()
        moved = torch.ones(len(centre))
        state = None
        prints = self.fingerprints(prepared) if refind else None
        # How much each recent live moment was like the place where the tracker thought it was.
        fitted = torch.zeros(len(centre), LISTEN_BACK)
        everyone = torch.arange(len(centre))
        positions, speeds, centres = [], [], []
        for step in range(live.shape[1]):
            scores, log_speed, state = self.run(prepared, slice(step, step + 1), centre[:, None], moved[:, None], state)
            speed = log_speed[:, 0].exp()
            position = centre + offsets(scores[:, 0])
            positions.append(position)
            speeds.append(speed)
            centres.append(centre)
            following = advance(centre, position + speed).clamp(max=reference.shape[1] - 1)
            moved = (following - centre).float()
            centre = following
            if prints is None:
                continue
            heard, known = prints
            there = known[everyone, position.round().long().clamp(0, reference.shape[1] - 1)]
            fitted = torch.cat([fitted[:, 1:], (heard[:, step] * there).sum(dim=-1, keepdim=True)], dim=1)
            if step >= LISTEN_BACK and step % (RATE // 2) == 0:
                recent = torch.arange(0, LISTEN_BACK, SEARCH_STEP)
                place, alike = best_place(heard[:, step - recent], known, centre)
                own = fitted[:, LISTEN_BACK - 1 - recent].mean(dim=1)
                jump = (alike - own > CLEARLY_BETTER) & ((place - position).abs() > RATE)
                if jump.any():
                    centre = torch.where(jump, place, centre)
                    moved = torch.where(jump, 1.0, moved)
                    # A fresh start: the memory belongs to the wrong place, and the new one gets a fair chance.
                    state = tuple(memory * ~jump[:, None] for memory in state)
                    fitted = torch.where(jump[:, None], alike[:, None], fitted)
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

    def fingerprints(self, prepared):
        return prepared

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
