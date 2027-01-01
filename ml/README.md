# Training the model

The model follows a soloist: it hears the microphone, compares it with a recording, and says where the
soloist is and how fast they play. This file explains how to train a new one, compare it with older
ones, and let the accompanist use it. Run all commands in `ml/`, after `setup.ps1` (see `CLAUDE.md`).

`python` below means `.venv/Scripts/python`.

## In short

```
python -m tracker.train 2027-02-more-pieces --kind place-speed --approach hybrid   # train and measure
python -m tracker.generations                                      # compare all generations
python -m tracker.generations use 2027-02-more-pieces              # let the accompanist use it
```

## Two choices: the kind of model, and what it learns from

`--kind` says what the model is and how it learns. Each kind is a module in `tracker/kinds/`:

| Kind | How it follows | How it is trained |
|---|---|---|
| `dtw-tempo` | Live DTW on learned fingerprints, then a tempo model with an LSTM | Fingerprints through an LSTM that is not used afterwards |
| `soft-dtw` | The same, but every place keeps a likelihood | Fingerprints and costs directly, by following |
| `place-speed` | Keeps the likelihood of every place *and relative speed* together. No tempo model | Everything directly, by following |

`--approach` says what it learns from, see below. Every combination is possible, and all are measured in
the same way. The conductor and the app only see a place, a speed and how alike the sound is, so they work with
any kind. To add a kind, write a module with the parts that `tracker/kinds/__init__.py` describes and add its name
there. `tests/test_live.py` shows how it must behave in rests and when the soloist stops: add it to `model` there.

## The two sorts of training data

Training needs pairs: a "live" performance, a reference, and for each moment of the one the matching
moment of the other. There are two ways to get them, each with its own folder.

| | `data/training/annotated/<piece>/` | `data/training/perturbed/<piece>/` |
|---|---|---|
| What you need | Several pianists playing the same piece | One recording or more, each used on its own |
| Work by hand | Start and end of each recording, in the annotation tool | None |
| Matching moments | Marks in `annotations/<piece>.json`, estimated, with straight lines in between | Known exactly, as the program makes the changes itself |
| Shows the model | How really different pianists sound: touch, timing, instrument, wrong notes | Pauses, ritenutos, accelerandi, rooms, microphones, noise |
| Does not show | Much variety in rooms and pauses | Another person's touch. Two variants stay more alike than two pianists |

**Annotated.** Open the recordings with `./gradlew :desktop:run`, set start and end, and place the marks
automatically. The tool puts the sound in the right folder.

**Perturbed.** Put a wav, flac, ogg or mp3 of at least a minute in a folder named after the piece. Only
solo piano, without other instruments. The same piece must have the same folder name in both places,
or a model could be tested on music that it knows.

From each recording 8 variants are made (`--variants`). Each gets another tempo that wanders, ritenutos,
accelerandi, held notes, pauses in which the sound dies away, hands that are not quite together,
loudness that changes, another tuning, room, microphone and noise. To hear what that is like:

```
python -m tracker.perturb <piece> --listen 2       # writes to data/rendered/variants/
```

Variants are kept as features in `data/features/variants/`, about 12 MB each. That folder can always be
deleted; they are made again, exactly the same. If you change how `perturb.py` makes them, increase
`VERSION` in that file.

## Training

```
python -m tracker.train <name> --kind dtw-tempo|soft-dtw|place-speed --approach annotated|perturbed|hybrid
```

| Approach | Trains on |
|---|---|
| `annotated` | Annotated pairs only |
| `perturbed` | Variants only |
| `hybrid` | Both, each half of the time, however much there is of either |

It uses all pieces that have data for the approach, except those of the benchmark. Useful options:
`--pieces` to choose them, `--seed` for another run with the same settings, `--note` to remember why you
did it. What happens, in this order:

1. The variants that do not exist yet are made.
2. Three **trackers** are trained at the same time: one on all pieces, which will be used, and two that
   each miss half of the pieces. Progress is in the `.log` files in the folder of the generation.
   A `place-speed` tracker first learns only to listen, with soft DTW (the `-first` files), and then everything.
3. For kinds with a separate **tempo model**, that is trained on how those two follow the pieces they missed.
   That way it learns how the tracker behaves on unknown music, which is how it will be used.
4. The benchmark measures the result.

Stopped halfway? Give the same command again. It continues where it was. How long a generation took
is in its `metadata.json`.

With only one piece, step 2 makes only the first tracker, and the tempo model learns from music that the
tracker knows. That works, but use at least two pieces for a serious model.

## The benchmark

Every generation is measured in the same way, on pieces that **no generation may train on**. They are in
`benchmark.json`, and training refuses them. Never choose settings by looking at the benchmark over
and over: then it slowly becomes training data too. Add a new test piece now and then.

| Test | Who follows whom | Why |
|---|---|---|
| `played` | Pianists following each other, unknown piece | **The one that counts most**: closest to real use |
| `stressed` | The same, but the soloist plays much more freely, with pauses, in another room | Robustness |
| `exact` | A recording following a variant of itself | Easier, but the truth is exact. Favours models trained on variants |
| `unseen` | Pianists following each other on the training pieces, by the trackers that missed that piece | More and harder music. Kinds with a tempo model do without it here, so only compare their tracker |

The columns: **tracker** is how far the estimated position of the soloist is off; **orchestra** is how far
the orchestra is off that plays along with it. *typical* is the error in the middle, *<300ms* the share of
the time within 300 ms, *>2s* the share of the time it was lost. *speed* is how wrong the estimated tempo is
and *rough* how restlessly the orchestra changes its speed (lower is better for both).

To measure again, for example after changing the benchmark: `python -m tracker.benchmark <name> ...`.
Raise `version` in `benchmark.json` when you change it, so that old and new numbers are never compared.

**Small differences mean nothing.** Training the same thing twice with another `--seed` gives different
numbers. Before believing that something is better, train both at least twice. And listen:

```
python -m tracker.render beethoven-fur-elise <name> --live 292392 --reference 90365
```

## Generations

Each trained model has its own folder, `data/models/<name>/`:

| File | Contents |
|---|---|
| `tracker.pt`, and for some kinds `tempo.pt` | The models that are used. They belong together |
| `without-1.pt`, `without-2.pt` | The trackers that missed some pieces, for step 3 and the test `unseen` |
| `metadata.json` | Kind, approach, recordings, settings, seed, version of the code, dates, note |
| `scores.json` | Results of the benchmark, also for every pair |
| `*.log` | Progress of the training |

- **The current model** is the one named in `data/models/current.txt`. The accompanist uses it. A new
  generation never becomes current by itself: choose it with `generations use`, and go back the same way.
- **Nothing deletes or overwrites a finished generation.** To remove one, delete its folder by hand, but
  not the current one.
- `data/models/earlier/` holds loose models from before there were generations. `separation/` is the
  model that splits piano and orchestra, which is not trained here.
- Like all of `data/`, models are not in git. Make a backup of what you cannot make again.

## A good way of working

1. Change one thing at a time: the kind, the data, the approach or a setting.
2. Train with two seeds: `--seed 0` and `--seed 1`, under two names.
3. Compare with `python -m tracker.generations`. Look at `played` first, then `unseen`, then the rest.
4. If it is clearly better, listen to it, try it in the accompanist, and only then make it current.
5. Write what you learned in `docs/plan.md`, also when it did not help.
