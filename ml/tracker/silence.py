"""Hears whether the soloist is playing, without a fixed limit for what counts as silence.

Microphones and rooms differ too much for one limit. Instead, a tone has to stand out from the background. The
background is learned all the time, for every note apart: it is what remains in the softest moments of the
last seconds. So noise and hum, which are always there, do not count, however loud they are, and a soft tone
does. Besides, sound that is very much softer than the playing so far is only the last of a resonance, or the
orchestra in the headphones."""

from collections import deque

import torch

from tracker.data import RATE

MEMORY = 20
"""Seconds from which the softest moment is taken."""
AVERAGE = 0.2
"""Share of the newest step in what is compared, as noise changes from moment to moment."""
TONES = 3
"""So many of the clearest tones are looked at: noise makes single ones stand out by chance."""
CLEAR = 12.0
"""They must be this many decibels above the background."""
RANGE = 45.0
"""Sound this many decibels below loud playing does not count..."""
LOWEST, HIGHEST, UNKNOWN = -85.0, -50.0, -65.0
"""...within these limits. The last is used until the soloist has played for a few seconds."""
KNOWN = 3 * RATE
FILLING = 6
"""Steps until the spectrum, which looks back in time, no longer sees the nothing from before the beginning."""
SETTLED = 25
"""Steps until the average is steady enough to learn the background from."""
EXPECTED = 10 ** (-55 / 10)
LEARNING = 5 * RATE
"""In the first seconds the background is not known, and who starts playing at once would be taken for it. So no
tone of it is then thought to be louder than EXPECTED, which is a noisy room."""


class Silence:
    def __init__(self, threshold: float | None = None):
        self.threshold = threshold
        """A fixed limit in decibels, if the user wants that."""
        self.smooth: torch.Tensor | None = None
        self.quick: torch.Tensor | None = None
        self.softest: deque[torch.Tensor] = deque(maxlen=MEMORY)
        self.steps = 0
        self.loud = -100.0
        self.heard = 0
        self.clear = 0.0
        """How many decibels the tones stand out now. Together with [limit] it decides."""

    @property
    def limit(self) -> float:
        """Softer sound does not count."""
        if self.threshold is not None:
            return self.threshold
        return UNKNOWN if self.heard < KNOWN else min(max(self.loud - RANGE, LOWEST), HIGHEST)

    def sounds(self, tones: torch.Tensor, level: float) -> bool:
        """[tones]: how loud each note is now, not relative. [level]: of all sound, in decibels."""
        self.steps += 1
        power = tones.square() + 1e-12
        if self.smooth is None or self.steps <= FILLING:
            self.smooth = self.quick = power
        else:
            self.quick = self.quick + (power - self.quick) * 0.5
            # A tone that has clearly gone must not linger in the average.
            self.smooth = torch.minimum(self.smooth + (power - self.smooth) * AVERAGE, 8 * self.quick)
        if self.steps > SETTLED:
            if not self.softest or self.steps % RATE == 0:
                self.softest.append(self.smooth)
            self.softest[-1] = torch.minimum(self.softest[-1], self.smooth)
        background = torch.stack(tuple(self.softest)).amin(dim=0) if self.softest else torch.full_like(power, EXPECTED)
        if self.steps <= LEARNING:
            background = background.clamp(max=EXPECTED)
        # The average fades slowly after a loud note, so the tones must also be there now.
        lately, now = (float((10 * torch.log10(heard / background)).topk(TONES).values[-1]) for heard in (self.smooth, power))
        self.clear = min(lately, now + CLEAR / 2)
        if self.threshold is not None:
            return level > self.threshold
        sounds = level > self.limit and self.clear > CLEAR
        if sounds:
            self.heard += 1
            # Loud playing is remembered for about a minute.
            self.loud = max(level, self.loud - 6 / (60 * RATE))
        return sounds
