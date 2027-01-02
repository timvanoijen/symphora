# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Symphora is a new project, built up in small steps. Only the modules under "Structure" exist; `docs/plan.md` describes what is intended.

## Commands

Use the Gradle wrapper (`.\gradlew.bat` in PowerShell, `./gradlew` in Git Bash):

```
./gradlew build                  # compile everything and run all tests
./gradlew :core:test             # tests of one module
./gradlew :core:test --tests "symphora.core.PieceTest"   # a single test class
./gradlew :desktop:run           # open the annotation tool (blocks until the window is closed)
./gradlew :desktop:accompany     # open the accompanist, which needs the Python part and trained models
```

The Python part lives in `ml/` and has its own Python, installed inside that folder (run from `ml/`):

```
powershell -ExecutionPolicy Bypass -File setup.ps1       # install uv, Python and the packages, once
.venv/Scripts/python -m pytest
.venv/Scripts/python -m tracker.train <name> --kind dtw-tempo|soft-dtw|place-speed --approach annotated|perturbed|hybrid    # a new generation of models
.venv/Scripts/python -m tracker.generations [use <name>]                     # compare generations, or choose the current one
.venv/Scripts/python -m tracker.benchmark <name>                             # measure a generation again
.venv/Scripts/python -m tracker.perturb [<piece>] [--listen 2]               # make variants of recordings, or hear some
.venv/Scripts/python -m tracker.evaluate <piece> ../data/models/<name>/tracker.pt [--without <part of an id>] [--pairs]
.venv/Scripts/python -m tracker.render <piece> [<name>] --live <part of an id> --reference <part of an id>   # hear the reference follow the live recording
.venv/Scripts/python -m tracker.separate <recording> ../data/accompaniments/<name>     # split piano and orchestra
.venv/Scripts/python -m tracker.accompany <solo.wav> ../data/accompaniments/<name> --name <result>   # what would happen live, to a file
.venv/Scripts/python -m tracker.sessions [latest|reported] [--from 60 --to 75] [--sound]   # replay what the user really played
```

No linter is configured yet.

## Structure

A Gradle multi-module monorepo. `desktop` depends on `core`.

- `core`: pure Kotlin. Pieces, tracks and marks, the time map between tracks, and the annotation JSON format.
- `ml`: Python, not part of the Gradle build. `features` turns audio into spectra without looking ahead, `data` makes training examples from pairs, `perturb` makes variants of single recordings, `kinds/` holds the kinds of model behind one interface (what each offers the conductor is in `kinds/__init__.py`), `material` chooses what they learn from, `train` trains a generation of one kind, `benchmark` measures it, `generations` keeps them apart and knows the current one. Read `ml/README.md` before training. `model`, `tracker_training`, `dtw` and `tempo` belong to the oldest kind, `dtw-tempo`. `silence` hears whether the soloist plays. `controller` turns estimates into the orchestra's speed, `render` writes the result to a sound file. For concertos: `separate` splits a recording, `guided` splits one with two pianos, `live` follows a soloist block by block and serves the app, `accompany` does the same with files, `stretch` plays the orchestra slower or faster (as `Sustainer` in the app), `tuning` measures how a piano is tuned. Models and cached features go to `data/`. Never delete a generation, and never train on the pieces in `ml/benchmark.json`.
- `desktop`: Compose Multiplatform desktop app, now the annotation tool. `Annotator` holds all state and actions, `AnnotatorScreen` and `Lane` draw it, `Menus` holds the window menu, `audio/` decodes, stretches, plays and aligns. `accompanist/` is a second app: `Accompanist` holds its state, `ChosenDevices` remembers the input and output, `Duet` plays along, `Python` runs the programs in `ml/`.

The app keeps annotations in `annotations/` (to be committed) and recordings in `data/` (ignored by git): originals in `raw/<piece>/`, training data in `training/annotated/<piece>/` (the WAVs the app uses) and `training/perturbed/<piece>/` (single recordings), models in `models/<generation>/` with the current one named in `models/current.txt`, separated concertos in `accompaniments/<name>/`, the last five sessions with the accompanist in `sessions/`. When the user reports a problem with the accompanist, replay the session first. Moments at which the user pressed the report button are in `reports.jsonl`; list them with `tracker.sessions`, and use `<name> --handled` only once the user agrees that it is solved. `AnnotatorTest` drives the real screen with mouse events and writes pictures to `desktop/build/screenshots`.

The playback thread must not read `derivedStateOf` values: computing them on two threads leaves the UI with stale ones.

Plugin and dependency versions live in `gradle/libs.versions.toml`. Both modules use a JDK 17 toolchain.

Declare Compose dependencies through the version catalog, not `compose.desktop.currentOs`, which is deprecated.

## Plan

Symphora is a virtual orchestra that listens to a soloist through a microphone and follows their playing. Read `docs/plan.md` before design or feature work: it holds the vision, decisions with reasons, milestones and open questions. Items marked [proposal] there are not agreed yet. Update it when a decision changes.
