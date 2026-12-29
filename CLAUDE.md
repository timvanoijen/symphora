# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Symphora is a new project, built up in small steps. Only the modules under "Structure" exist; `docs/plan.md` describes what is intended.

## Commands

Use the Gradle wrapper (`.\gradlew.bat` in PowerShell, `./gradlew` in Git Bash):

```
./gradlew build                  # compile everything and run all tests
./gradlew :backend:test          # tests of one module
./gradlew :backend:test --tests "symphora.backend.MainTest"   # a single test class
./gradlew :backend:run           # run the backend
./gradlew :desktop:run           # open the desktop app (blocks until the window is closed)
```

No linter is configured yet.

## Structure

A Gradle multi-module monorepo. The modules do not depend on each other yet.

- `backend`: plain Kotlin/JVM application. No web framework has been chosen yet.
- `desktop`: Compose Multiplatform desktop app.

Plugin and dependency versions live in `gradle/libs.versions.toml`. Both modules use a JDK 17 toolchain.

Declare Compose dependencies through the version catalog, not `compose.desktop.currentOs`, which is deprecated.

## Plan

Symphora is a virtual orchestra that listens to a soloist through a microphone and follows their playing. Read `docs/plan.md` before design or feature work: it holds the vision, decisions with reasons, milestones and open questions. Items marked [proposal] there are not agreed yet. Update it when a decision changes.
