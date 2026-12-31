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
.venv/Scripts/python -m tracker.train <piece> --name <model> --without <part of a recording id>
.venv/Scripts/python -m tracker.evaluate <piece> ../data/models/<model>.pt [--without <part of an id>] [--pairs]
.venv/Scripts/python -m tracker.render <piece> ../data/models/<model>.pt --live <part of an id> --reference <part of an id> --dtw
.venv/Scripts/python -m tracker.tempo <piece>=<model> ... --test <piece>=<model> --name <tempo model>   # then render with --tempo instead of --dtw
.venv/Scripts/python -m tracker.separate <recording> ../data/accompaniments/<name>     # split piano and orchestra
.venv/Scripts/python -m tracker.accompany <solo.wav> ../data/accompaniments/<name> --name <result>   # what would happen live, to a file
```

No linter is configured yet.

## Structure

A Gradle multi-module monorepo. `desktop` depends on `core`.

- `core`: pure Kotlin. Pieces, tracks and marks, the time map between tracks, and the annotation JSON format.
- `ml`: Python, not part of the Gradle build. `features` turns audio into spectra without looking ahead, `data` makes training examples from annotated pairs, `model` holds the trackers, `train` and `evaluate` run them. `dtw` is live DTW, `tempo` learns the speed on top of it, `controller` turns estimates into the orchestra's speed, `render` writes the result to a sound file. For concertos: `separate` splits a recording, `guided` splits one with two pianos, `live` follows a soloist block by block and serves the app, `accompany` does the same with files, `tuning` measures how a piano is tuned. Models and cached features go to `data/`.
- `desktop`: Compose Multiplatform desktop app, now the annotation tool. `Annotator` holds all state and actions, `AnnotatorScreen` and `Lane` draw it, `Menus` holds the window menu, `audio/` decodes, stretches, plays and aligns. `accompanist/` is a second app: `Accompanist` holds its state, `Duet` plays along, `Python` runs the programs in `ml/`.

The app keeps annotations in `annotations/` (to be committed) and recordings in `data/` (ignored by git): originals in `raw/<piece>/`, the WAVs it uses in `converted/<piece>/`, separated concertos in `accompaniments/<name>/`. `AnnotatorTest` drives the real screen with mouse events and writes pictures to `desktop/build/screenshots`.

The playback thread must not read `derivedStateOf` values: computing them on two threads leaves the UI with stale ones.

Plugin and dependency versions live in `gradle/libs.versions.toml`. Both modules use a JDK 17 toolchain.

Declare Compose dependencies through the version catalog, not `compose.desktop.currentOs`, which is deprecated.

## Plan

Symphora is a virtual orchestra that listens to a soloist through a microphone and follows their playing. Read `docs/plan.md` before design or feature work: it holds the vision, decisions with reasons, milestones and open questions. Items marked [proposal] there are not agreed yet. Update it when a decision changes.
