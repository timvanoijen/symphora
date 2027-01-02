"""Keeps the last sessions with the accompanist, to find out afterwards what went wrong.

Each is a folder in data/sessions/, named after the moment it began:

    solo.wav        what the tracker heard, from the first block on
    session.jsonl   how it began, and then every command and every decision, with the number of its block
    reports.jsonl   only if the soloist pressed "Report a problem": when. Such a session is kept until --handled
    notes.jsonl     what the soloist wrote about those reports, if anything. Written by the app

Run as a program it plays a session again with the present code and compares:

    python -m tracker.sessions                               what is there
    python -m tracker.sessions latest                        what happened, and what would happen now
    python -m tracker.sessions latest --from 60 --to 75      step by step, in seconds of the session
    python -m tracker.sessions latest --sound                also write both to data/rendered/sessions/
    python -m tracker.sessions reported                      the last one with a report, and what led up to it
    python -m tracker.sessions <name> --handled              its reports have been dealt with

A report is often pressed some seconds after the problem."""

import argparse
import json
import re
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from tracker import generations
from tracker.data import RATE, ROOT

SESSIONS = ROOT / "data" / "sessions"
KEPT = 5
SHORTEST = 5
"""Seconds. A session that is shorter does not push out a longer one."""
SOUND_RATE = 44100
NAME = re.compile(r"\d{4}-\d\d-\d\d-\d{6}(-\d+)?")
FILES = ("solo.wav", "session.jsonl")
REPORTS, NOTES, HANDLED = "reports.jsonl", "notes.jsonl", "handled.jsonl"
BEFORE, AFTER = 15, 3
"""How many seconds around a report are shown."""


def sessions(folder: Path) -> list[Path]:
    """Oldest first."""
    return sorted(path for path in folder.glob("*") if NAME.fullmatch(path.name) and (path / FILES[1]).exists())


def seconds(session: Path) -> float:
    sound = session / FILES[0]
    return max(0, sound.stat().st_size - 44) / 2 / SOUND_RATE if sound.exists() else 0.0


def reports(session: Path) -> list[dict]:
    """With the note that belongs to each of them, if there is one."""
    def lines(name: str) -> list[dict]:
        path = session / name
        return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []

    found = lines(REPORTS)
    for note in lines(NOTES) if found else []:
        found[note["report"]]["note"] = note["note"]
    return found


def tidy(folder: Path, keep: int):
    """Removes the oldest sessions, and those in which hardly anything was played. Reported ones stay."""
    found = [session for session in sessions(folder) if not (session / REPORTS).exists()]
    long = [session for session in found if seconds(session) >= SHORTEST]
    for session in set(found) - set(long[-keep:]):
        for name in (*FILES, NOTES, HANDLED):
            (session / name).unlink(missing_ok=True)
        # Stays if someone has put something else in it.
        if not any(session.iterdir()):
            session.rmdir()


class Recorder:
    """Writes a session while it goes on, so that nothing is lost when the app is closed. Playing matters more:
    if writing fails, it stops recording."""

    def __init__(self, folder: Path, concert: str, generation: str, command: dict):
        self.blocks = 0
        self.sound = self.log = None
        self.reports = 0
        try:
            tidy(folder, KEPT - 1)
            name = datetime.now().strftime("%Y-%m-%d-%H%M%S")
            path = next(p for p in (folder / (name + end) for end in ["", *(f"-{i}" for i in range(2, 100))]) if not p.exists())
            path.mkdir(parents=True)
            self.path = path
            self.file = open(path / FILES[0], "wb")
            self.sound = wave.open(self.file, "wb")
            self.sound.setnchannels(1)
            self.sound.setsampwidth(2)
            self.sound.setframerate(SOUND_RATE)
            self.log = open(path / FILES[1], "w", encoding="utf8")
            self._note({"concert": concert, "generation": generation, **command})
        except (OSError, StopIteration) as problem:
            self._give_up(problem)

    def _note(self, line: dict):
        self.log.write(json.dumps(line) + "\n")
        self.log.flush()

    def _give_up(self, problem):
        print(f"This session is not recorded: {problem}", file=sys.stderr)
        self.close()

    def command(self, command: dict):
        """Comes before the next block."""
        if self.log:
            try:
                self._note({"block": self.blocks, "command": command})
            except OSError as problem:
                self._give_up(problem)

    def report(self, details: dict) -> dict:
        """Something strange happened just now. Returns whether that was stored, and where."""
        if not self.log:
            return {"reported": False}
        try:
            with open(self.path / REPORTS, "a", encoding="utf8") as file:
                file.write(json.dumps({"second": self.blocks / RATE, **details}) + "\n")
            self.reports += 1
            return {"reported": True, "session": self.path.name, "number": self.reports - 1}
        except OSError as problem:
            print(f"The report is not stored: {problem}", file=sys.stderr)
            return {"reported": False}

    def heard(self, block: bytes, decision: dict):
        if self.log:
            try:
                self.sound.writeframes(block)
                self.file.flush()
                self._note({"block": self.blocks, **decision})
                self.blocks += 1
            except OSError as problem:
                self._give_up(problem)

    def close(self):
        for file in (self.sound, getattr(self, "file", None), self.log):
            try:
                if file:
                    file.close()
            except OSError:
                pass
        self.sound = self.log = None


def read(session: Path) -> tuple[dict, dict[int, list[dict]], list, np.ndarray]:
    """How it began, the commands before each block, the decisions, and the sound in blocks of 16-bit samples."""
    from tracker.live import STEP_SAMPLES, Decision

    lines = []
    for line in (session / FILES[1]).read_text(encoding="utf8").splitlines():
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            # The app was closed while writing this.
            break
    begin, commands, decisions = lines[0], {}, []
    for line in lines[1:]:
        block = line.pop("block")
        if "command" in line:
            commands.setdefault(block, []).append(line["command"])
        else:
            decisions.append(Decision(**line))
    sound = (session / FILES[0]).read_bytes()[44:]
    data = np.frombuffer(sound[: len(sound) // 2 * 2], "<i2")
    count = min(len(data) // STEP_SAMPLES, len(decisions))
    return begin, commands, decisions[:count], data[: count * STEP_SAMPLES].reshape(-1, STEP_SAMPLES)


def replay(session: Path, score, model, automatic: bool = False) -> list:
    """The decisions that the present code makes. [automatic]: whatever limit for silence the user had chosen."""
    from tracker.live import Performance, obey

    begin, commands, _, sound = read(session)
    performance = Performance(score, model, begin["start"], None if automatic else begin["threshold"], begin.get("tuning"))
    result = []
    for i, block in enumerate(sound):
        for command in commands.get(i, []):
            if not (automatic and "threshold" in command):
                obey(performance, command)
        result.append(performance.play(torch.from_numpy(block.astype(np.float32) / 32768)))
    return result


def story(decisions: list) -> list[str]:
    """When the orchestra began to lead, follow or wait, leaving out very short moments."""
    lines, told = [], None
    for i, decision in enumerate(decisions):
        steady = all(d.state == decision.state for d in decisions[i : i + RATE // 4])
        if decision.state != told and steady:
            lines.append(f"{i / RATE:7.1f} s  {decision.state:9} orchestra at {decision.position:6.1f}, soloist at {decision.soloist:6.1f}, {decision.level:4.0f} dB")
            told = decision.state
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", help="its name, latest or reported")
    parser.add_argument("--from", dest="begin", type=float, help="show every step from here")
    parser.add_argument("--to", type=float)
    parser.add_argument("--generation", help="another than the one that was used")
    parser.add_argument("--automatic", action="store_true", help="find out what is silence, whatever limit was chosen")
    parser.add_argument("--sound", action="store_true")
    parser.add_argument("--handled", action="store_true", help="the reports have been dealt with, so the session may go")
    parser.add_argument("--folder", type=Path, default=SESSIONS, help="where the sessions are")
    options = parser.parse_args()
    found = sessions(options.folder)
    if not options.session:
        for session in found:
            begin = json.loads((session / FILES[1]).open(encoding="utf8").readline())
            print(f"{session.name}  {seconds(session):5.0f} s  from {begin['start']:5.1f}  {begin['concert']}"
                  + "".join(f"  REPORTED at {report['second']:.0f} s" + (f" ({report['note']})" if "note" in report else "") for report in reports(session)))
        return
    if not found:
        raise SystemExit("There are no sessions yet.")
    if options.session == "reported":
        found = [session for session in found if reports(session)]
        if not found:
            raise SystemExit("Nothing has been reported.")
    session = found[-1] if options.session in ("latest", "reported") else options.folder / options.session
    if options.handled:
        if (session / REPORTS).exists():
            (session / REPORTS).replace(session / HANDLED)
        return

    from tracker.live import load_score

    torch.set_num_threads(2)
    begin, commands, before, sound = read(session)
    concert = ROOT / "data" / "accompaniments" / begin["concert"]
    model = generations.load(options.generation or begin["generation"])
    now = replay(session, load_score(concert, model), model, options.automatic)
    print(f"{session.name}: {begin}")
    for block, given in commands.items():
        print(f"{block / RATE:7.1f} s  {given}")
    print("What happened:", *story(before), sep="\n")
    apart = np.array([abs(a.position - b.position) for a, b in zip(before, now)])
    other = np.flatnonzero((apart > 0.1) | np.array([a.state != b.state for a, b in zip(before, now)], bool))
    if len(other):
        print(f"Now it is different from {other[0] / RATE:.1f} s on, by at most {apart.max():.1f} s:", *story(now), sep="\n")
    else:
        print("The same happens now.")
    parts = [(report["second"] - BEFORE, report["second"] + AFTER, RATE // 4) for report in reports(session)]
    for report in reports(session):
        print("REPORTED:", report)
    if options.begin is not None or options.to is not None:
        parts = [(options.begin or 0, len(now) / RATE if options.to is None else options.to, 1)]
    for start, end, every in parts:
        print("   time | then: orchestra soloist speed | now: orchestra soloist speed alike level")
        for i in range(max(0, int(start * RATE)), min(int(end * RATE), len(now)), every):
            a, b = before[i], now[i]
            print(f"{i / RATE:7.2f} | {a.state:9} {a.position:7.2f} {a.soloist:7.2f} {a.speed:4.2f} | {b.state:9} {b.position:7.2f} {b.soloist:7.2f} {b.speed:4.2f} {b.alike:5.2f} {b.level:4.0f}")
    if options.sound:
        from tracker.accompany import render
        from tracker.separate import read_stereo, write

        solo = np.repeat(sound.reshape(-1, 1).astype(np.float32) / 32768, 2, axis=1)
        orchestra = read_stereo(concert / "orchestra.wav")
        for name, decisions in (("then", before), ("now", now)):
            mixed = render(decisions, solo, orchestra, decisions[-1].tuning)
            path = ROOT / "data" / "rendered" / "sessions" / f"{session.name}-{name}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, mixed / max(1.0, np.abs(mixed).max() / 0.98))
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
