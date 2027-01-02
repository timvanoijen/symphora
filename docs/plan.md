# Symphora: the plan

Written 2026-12-29 from a shared ChatGPT conversation. That copy held ChatGPT's answers but almost none of Tim's own messages, so "settled" below often means "ChatGPT's reply shows Tim proposed or accepted it". Items marked **[proposal]** are Claude's additions and are not yet agreed.

## Status and next step

Agreed so far: the settled decisions and the tracker, controller and training design below.

The first version of the annotation tool exists (see "Annotation tool"). Next: Tim tries it on real recordings, then places marks automatically in the 3-5 performances for the first experiment, which completes milestone 1.

## Vision

A virtual orchestra that follows a soloist. A musician plays the solo part of a concerto on an acoustic instrument into a microphone. The app works out where they are in the piece and plays the orchestra along with them, following rubato, fermatas, pauses and cadenzas.

The accompaniment comes from a real recording, eventually split automatically into soloist and orchestra. Separation is an existing technology; the distinguishing part is following an expressive performance.

Target user: the expressive classical musician, not metronomic or pop playing. First test piece: Chopin, Piano Concerto No. 2.

## How it works

Preparation, once per piece:

    recording -> separation -> solo stem -> features (CQT) = the reference
                            -> orchestra stem              = the accompaniment

Live:

    microphone -> features -> tracker -> position, tempo, confidence
                                      -> follower (decides) -> time-stretched orchestra -> headphones

## Settled decisions

| Topic | Decision | Reason |
|---|---|---|
| Input | Microphone audio. No MIDI and no transcription, not even internally | Must work for any acoustic instrument |
| Method | Compare live audio with a reference recording of the solo part | No score needed |
| Coordinate | Continuous musical position: measure + fraction (42.5 is halfway through measure 42) | Shared by all performances, whatever their duration |
| Annotation | A human marks the same musical moments in every performance, and nothing else. Start and end first, then marks in between wherever linear interpolation is audibly off (Tim, 2026-12-29; this replaces marking every count). No labels for fermata, rubato or cadenza | Those show up in the timing; keeps data collection simple |
| Tracker | One LSTM shared by all pieces, trained directly on annotated pairs of performances. Input: live CQT plus a window of reference CQT around the estimated position. Output: relative position (offset in the window) and relative speed | Bounded computation; fits references of any length |
| No DTW tracker first | Go straight to the LSTM (Tim, 2026-12-29) | Learning to work with LSTMs is itself a goal of the project |
| Lost position | A separate global search, using conventional matching (cross-correlation or DTW) at first | "Where am I?" and "where am I going?" are different problems |
| CNN encoder | Not in the first version | Add only if experiments show raw CQT falls short |
| Training data | Several annotated real performances, multiplied by synthetic tempo changes with transformed labels, plus noise and room effects | Accurate labels at little cost |
| Evaluation | On whole performances by pianists absent from training, synthetic versions included | Otherwise the scores mislead |
| Control | The tracker only publishes estimates. A separate PD-type controller with tunable parameters turns them into the orchestra's playing speed | One bad estimate must not make the orchestra jump |
| Audio callback | Never runs the model, blocks or allocates | Avoids glitches |
| Source separation | Late, offline, replaceable | Otherwise failures cannot be traced to their cause |
| First version | Local desktop app with files on disk. No server, database or Docker | Nothing needs them yet |
| Languages | As much Kotlin as possible; Rust for real-time audio; Python for machine learning | Tim's preference, plus each ecosystem's strength |

Intended stack: Compose Desktop; Rust with CPAL and a lock-free ring buffer; PyTorch exported to ONNX and run with ONNX Runtime on the JVM; Rubber Band for time stretching; Demucs or similar for separation.

### Considered and dropped or postponed

- Predicting an absolute timestamp directly.
- Attention over the complete reference; replaced by the sliding window.
- A contrastively trained CNN, as one embedding per passage or as an embedding sequence. This is the first thing to revisit if raw CQT falls short.
- Klarinet or PortAudio for audio; replaced by Rust with CPAL.
- C++ with JUCE; only attractive for plugin hosting or DAW-like features.

## Gaps and corrections [proposal]

1. **The orchestra sometimes leads.** During orchestral passages the soloist is silent and there is nothing to track; Chopin 2 opens with a long one. Because the controller always outputs a speed, the orchestra can simply keep playing, easing back to 1.0 while the reference solo part is silent. It must still wait for a late entry.
2. **Chopin 2 is a poor cadenza test.** ChatGPT credits it with substantial cadenzas, but it has no big traditional one. It is still a good rubato test. Pick another piece for cadenzas.
3. **The network cannot output measure numbers.** It only hears audio. It should predict an offset inside the reference window; the reference's annotations convert that to a musical position. As a result, a new piece needs no annotation when both stems come from the same recording.
4. **Training can teach a shortcut.** If the reference window is always centred on the right answer, the network learns to say "centre". Windows need random offsets, and training must include the tracker's own errors feeding into its next window.
5. **Do not pair a recording with its own stretched copy only.** Matching identical sound is too easy. Use different performances for reference and live wherever possible.
6. **Compare with doing nothing.** Always report the score of "offset 0, speed 1.0" next to the LSTM's. A network that does not clearly beat it is not listening.
7. **Features have latency.** A standard CQT needs roughly half a second of audio for the lowest piano notes. The live version needs shorter windows in the bass. The chat's 10-20 frames per second also means steps of 50-100 ms: fine for tracking, too coarse for tight ensemble without prediction in between.
8. **Training and live features must match.** Computing them with librosa in training and other code live invites silent errors. Write one specification with shared test files that every implementation must reproduce.
9. **Annotations need care.** A fermata only appears as a standstill if its start and end are both marked at the same position. Written repeats need unrolled measure numbers, so that a position occurs once. Clicking adds human reaction time, so marks must be easy to nudge.
10. **Licences.** Rubber Band is GPL or paid, which matters if Symphora is distributed closed-source; Signalsmith Stretch is a permissive alternative to compare. Commercial recordings stay out of git, and their use in a distributed product needs checking.
11. **Android affects the Rust link.** JNI works on both desktop and Android; Java's newer native-call API does not exist on Android. JNI is therefore the likely choice, and does not require a newer JDK.

## Tracker and controller, first version (agreed 2026-12-29)

For reference A and live performance B, sharing marks that are dense enough to interpolate between, at live time t:

- `p` = musical position of B at t; `r` = the time at which A reaches p.
- `c` = r + a random error; the reference window is cut around c.
- Targets: offset = r - c, and speed = how fast r advances per second of live time, smoothed over a few counts because clicks are imprecise.

Example: at 60.0 s, B is at count 84, which A reaches at 52.0 s. The window is cut around a wrong guess of 51.2 s. The targets are offset +0.8 s and, if B plays slightly slower there, speed 0.9. The LSTM then moves to the next live frame and keeps its memory.

The window has a fixed length in seconds (start with 4 before and 4 after), not measures, so the input size is constant and an imported piece needs no annotation. The next window follows the tracker's own estimate, not the orchestra's position.

    orchestra speed = estimated speed + Kp * error + Kd * rate of change of error
    error           = estimated soloist position - orchestra position

Train the LSTM first, then tune Kp and Kd in simulation on timing error and smoothness. Start with Kd = 0: the estimated speed already supplies most of what the D term would add.

If both were trained together, one could hide the other's mistakes.

### Training

- Every pair of performances works in both directions: 5 performances give 20 combinations. Tempo-stretched copies add more, and need enough variation that always answering "speed 1.0" fails.
- Keep one pianist entirely out of training, stretched copies included, as the test.
- Begin with windows cut around the true position plus a random error. Later, let the network run on its own estimates, as it will live, so that it learns to recover from its own drift.

### First experiment

One short solo piece of 2-3 minutes in 3-5 performances, annotated until each pair sounds aligned.

1. Check that the LSTM can learn one pair by heart. If not, something is broken.
2. Train on all pairs except the held-out pianist.
3. Test on that pianist, next to the score of always answering "offset 0, speed 1.0".

### First results (2026-12-30)

Built in `ml/`, with only the nocturne: 5 recordings. Two versions got the same data: **direct**, where the LSTM gets the live spectrum and all spectra of the window (7.4 million weights), and **comparing**, where a small shared layer first turns both sides into a curve of how much each place in the window sounds like the last 0.4 s of live sound (0.2 million weights). Both score every place in the window instead of giving one number, and are told how far the window moved. Live features use only past audio. Training changes tempo, key and sound at random; orange parts are heard but not scored.

Following Diana Hughes, who was kept out of all training and choices, on the tracker's own estimates for the whole piece, averaged over the 4 other recordings as reference:

| | Typical error | Within 100 ms | Within 300 ms | More than 2 s off |
|---|---|---|---|---|
| Offset 0, speed 1.0 | 8.9 s | 2% | 6% | 74% |
| Highest similarity, no learning | 23.4 s | 30% | 45% | 51% |
| Comparing | 0.055 s | 73% | 88% | 6% |

- Beginning 2 s too far ahead made no difference to the result.
- It slips at a few places and then finds its way back, on three of the four references somewhere between 2:12 and 2:32 of Hughes' recording. Whether the music or the marks cause that has not been checked.
- Direct did not learn within the time given: no better than always guessing the centre, after 14 minutes on one pair, and also after 8 minutes (350 updates) on that pair without any random changes. Comparing got the latter down to 0.04 s in 36 seconds. Much longer training or a GPU might change that, so this is not proof that it cannot work. Direct was therefore not trained on four pianists.
- **[proposal]** Continue with comparing and drop direct.
- The score of the best place is a usable but imperfect confidence: when it was at least 0.9 (39% of the time), 2% of the answers were still more than 1 s off.
- This says nothing about unknown music: the piece itself was in the training data.

### Unknown music and getting lost (2026-12-30)

Each model was trained on one piece (nocturne or Fantaisie-Impromptu, 4-5 recordings each) and followed the other, on all pairs except Diana Hughes'. The typical error was 0.06-0.07 s, about the same as on a known piece: the tracker learns to compare sounds, not the notes of one piece.

Its weak point was getting lost, nearly always at the same few places in the music. In doubt it walked back through the piece until the right place was out of sight. Now **the window never moves back, and forward at most 3 times normal speed**. Share of the time more than 2 s off:

| Following | Before | Rule, old weights | Rule, trained with it (two runs) | The same two runs, with re-finding |
|---|---|---|---|---|
| Nocturne (12 pairs) | 11% | 4% | 13%, 4% | 2%, 1% |
| Fantaisie-Impromptu (20 pairs) | 24% | 1% | 2%, 11% | 2%, 5% |

- The differences between two runs are large, because a few pairs at one difficult place decide them. Training with the rule has not been shown to be better than only following with it. Compare changes on several runs.
- With only the rule, the tracker could still stand still at a difficult place until the right place was more than 4 s ahead.
- So **the tracker finds its place again**: every half second it compares the last 8 s of sound with all places from 10 s back to 30 s ahead, and jumps if one is clearly more alike (by 0.25) than where it has been. In a trial all 8 jumps were correct; with 0.15 some were wrong. The setting was chosen on these same two pieces, so check it on new ones, above all where a theme returns within the search range.
- A soloist who stops and goes back, as in practising, is left for later (Tim, 2026-12-30).

### Third piece: Für Elise (2026-12-30)

Nobody had looked at this piece while designing or adjusting the tracker. All 12 pairs of its 4 recordings, averages; two training runs for each kind of model:

| | Typical error | Within 100 ms | Within 300 ms | More than 2 s off |
|---|---|---|---|---|
| Highest similarity, no learning | 0.09-21 s | 40% | 66% | 22% |
| Trained on the nocturne | 0.051 s | 73-75% | 90% | 0.0-0.2% |
| Trained on the Fantaisie-Impromptu | 0.044-0.049 s | 76-78% | 91% | 0.2-0.7% |
| Trained on both | 0.048 s | 77-78% | 91-92% | 0.0-0.1% |

- The models trained on both pieces made no jumps here, so the returning theme did not mislead them. It also means that re-finding was not needed, and so not tested, on this piece.
- A second training piece made little difference. This piece may be too easy to show one: its orange share is only 0-8%.
- Errors above 300 ms are more often early (6%) than late (2%): the tracker runs ahead more than it lags.
- Live DTW turned out to be a stronger opponent, see below.

### Live DTW against the LSTM, and the controller (2026-12-30)

Live DTW hears only the past, like the LSTM, but keeps the cost of the best path to every place in the whole reference. It was tried on the raw CQT, and on the fingerprints that the comparing model learned together with its LSTM. All pairs, each piece unknown to the models, two training runs each:

| Within 300 ms / more than 2 s off / typical error | Nocturne | Fantaisie-Impromptu | Für Elise |
|---|---|---|---|
| Raw CQT with live DTW | 89% / 1.0% / 0.067 s | 89% / 3.0% / 0.052 s | 90% / 0.4% / 0.037 s |
| LSTM | 90% / 1-2% / 0.063 s | 88-90% / 2-5% / 0.055 s | 91-92% / 0.0-0.1% / 0.048 s |
| **Learned fingerprints with live DTW** | **94% / 0.1-0.2% / 0.051-0.053 s** | **95% / 0.3% / 0.047-0.048 s** | **96% / 0.0% / 0.032-0.034 s** |

- Fingerprints with DTW are best on every piece and in every training run. The learned comparison of sounds is the valuable part; the LSTM behind it is not yet better than DTW.
- DTW needed one correction. The features describe sound of about 0.17 s ago, so with a slow soloist the match is too far ahead. The LSTM had learned to allow for that by itself.
- DTW's settings and this delay were chosen on the two Chopin pieces, not on Für Elise.
- Possible bias: the marks come from offline DTW, which may favour live DTW. Marks checked by ear are needed to be sure.
- Giving the LSTM loudness and newly struck notes, live and in the window, did not help and was removed: it ran ahead just as often.
- **Controller**: kp 1.5, kd 0, estimated speed averaged over 0.25 s, the middle error of the last 0.45 s, at most 2 per second change of speed. Chosen from 45 combinations on the Chopin pieces. On Für Elise the orchestra is typically 0.084 s off and 90% of the time within 300 ms, so the controller now loses more than the tracker. With the LSTM the result is about as exact, but the speed changes nearly twice as much.
- `tracker.render` lets the reference play along with a live recording, in a stereo file in `data/rendered/`.
- **[proposal]** Use fingerprints with live DTW as the tracker, and look for the LSTM's place on top of it: predicting speed and what comes next, which DTW cannot do.

### Learning the tempo (2026-12-31)

Tim was not convinced by the rendered result and suspected that the similarity curve loses the tempo. First the speed given to the controller was replaced by the true one, with the positions still from fingerprints with live DTW. Typical distance between orchestra and soloist, all pairs:

| Speed given to the controller | Nocturne | Fantaisie-Impromptu | Für Elise |
|---|---|---|---|
| Always 1.0 | 0.138 s | 0.136 s | 0.152 s |
| Slope of DTW's positions over 2 s (as rendered before) | 0.106 s | 0.120 s | 0.084 s |
| True speed over the last second | 0.073 s | 0.082 s | 0.055 s |
| True speed over the next half second | 0.053 s | 0.056 s | 0.033 s |

- So tempo matters much. On the Chopin pieces the slope was hardly better at predicting the next half second than "always 1.0" (off by 14-15% against 15%).
- `tracker.tempo` is a small LSTM on top of live DTW. It corrects the position and predicts the speed over the next half second. Its clues: how DTW moved; the similarity curve; struck notes, live and in the reference, including those still to come; and how well the last 1, 2 and 4 s fit the reference at each of 17 speeds.
- On unknown pieces the speed was off by 11%, 12% and 8% instead of 13%, 14% and 11%.
- With controller settings that change speed about as much as before, the orchestra was typically 0.10, 0.09 and 0.08 s off instead of 0.12, 0.11 and 0.09 s. Retuning the controller without any learning already gave part of that: 0.11, 0.11 and 0.08 s. These are averages of two training runs, and the settings were chosen on the Chopin pieces.
- The final program, trained twice on both Chopin pieces, gave 0.070 and 0.079 s on Für Elise against 0.082 s without it. That is a modest gain, and it varies between runs.
- All clues were about 6% better than DTW's path alone, on every piece. The richer information helps, but less than learning at all.
- Hearing the present tempo as well as the marks tell it would gain far more than was won so far. The marks are straight lines between placed moments, so they say little about tempo within a beat.
- **[proposal]** Next: train the fingerprints and the tempo together, on more pieces.

### Training data without marks, and other kinds of model (2027-01-01)

**Data** (Tim's idea): make variants of a single recording, with other tempos, pauses, ritenutos, rooms and so on, so that the matching moments are known exactly and nobody has to place marks. `tracker.perturb` does this. A generation is trained on `annotated` pairs, on `perturbed` ones, or on both (`hybrid`), and measured on Für Elise, which is never trained on. See `ml/README.md`.

**Model** (Tim's criticism): learning fingerprints through an LSTM and then using them with DTW is a detour, and the tempo model is too complicated. So `ml` now supports several kinds of model behind one interface. Two new ones are trained directly by following: `soft-dtw`, and `place-speed`, which keeps the likelihood of every place and speed together and needs no tempo model. Speed is relative to the recording, not in BPM: that needs no knowledge of beats, and is what the conductor uses.

Orchestra on Für Elise, averages of two training runs on the same ten Chopin recordings:

| Kind | Data | Typical error | Within 100 ms | Within 300 ms | Within 300 ms, freer soloist |
|---|---|---|---|---|---|
| `dtw-tempo` | annotated | 0.070 s | 60% | 91.0% | 83.6% |
| `dtw-tempo` | perturbed | 0.071 s | 60% | 90.7% | 82.9% |
| `dtw-tempo` | hybrid | 0.071 s | 61% | 91.6% | 84.5% |
| `dtw-tempo` | hybrid, with 4 Brahms recordings | 0.069 s | 62% | 92.1% | 84.2% |
| `soft-dtw` | annotated | 0.062 s | 65% | 93.0% | 82.4% |
| `soft-dtw` | hybrid | 0.062 s | 62% | 91.3% | 79.9% |
| `place-speed` | annotated | 0.046 s | 77% | 95.4% | 87.6% |
| **`place-speed`** | **hybrid** | **0.042 s** | **79%** | **95.9%** | **89.3%** |

- **The kind of model matters much more than the data.** `place-speed` is best in all four runs, also on the training pieces with trackers that never heard them (0.076 s against 0.110 s; the other kinds do that test without a tempo model).
- `soft-dtw` is more exact than `dtw-tempo` in the typical case, but gets lost more often: with a freer soloist 4% of the time more than 2 s off, against 0.6%.
- Perturbed data alone is nearly as good as annotated data, tried with `dtw-tempo` only. Hybrid is slightly better for `place-speed`, in both runs; for the other kinds the difference is not clear.
- `place-speed` changes the orchestra's speed a little less smoothly (roughness 0.44 against 0.40, and 0.56 against 0.48 with a freer soloist). The conductor's settings were chosen for `dtw-tempo`.
- It takes 1.7 ms for each block of 50 ms with Chopin 2, against 3.7 ms for `dtw-tempo`.
- One benchmark piece of four recordings is a narrow basis, and design choices for the new kinds were made on the two Chopin pieces.

Whole concerto movements, as they would go live, while the piano plays. `dtw-tempo` is the generation in use then, the other column shows two runs of `place-speed`, hybrid:

| | Within 100 ms: `dtw-tempo` | `place-speed` | Within 300 ms: `dtw-tempo` | `place-speed` |
|---|---|---|---|---|
| Mozart 12, orchestra A follows pianist B | 67% | 71%, 70% | 96% | 95%, 95% |
| Mozart 12, orchestra B follows pianist A | 68% | 70%, 70% | 96% | 97%, 96% |
| Chopin 2, orchestra follows the soloist of the two-piano recording | 59% | 61%, 62% | 93% | 94%, 95% |
| Chopin 2, the second piano follows the soloist with orchestra | 57% | 60%, 61% | 93% | 94%, 94% |

- So the gain on concertos is small. The truth is only known to 0.1 s there, which hides part of any gain in exactness.
- Both kinds are more than a second off for 1 to 5 s per movement, mostly at the same places. In one Mozart version, `place-speed` was 1.4 to 2 s longer off around the end of the cadenza, in both runs.
- **The accompanist uses `place-speed`, trained on hybrid data** (Tim, 2027-01-01): generation `2027-01-01-place-speed-hybrid-1`.
- **[proposal]** Next: tune the conductor for it, on the Chopin solo pieces.

## The accompanist, first version (2026-12-31)

Tim wanted to test the feasibility of the actual use before improving the models further. This brings parts of milestones 4 to 7 forward. `./gradlew :desktop:accompany` opens an app that separates a recording of a concerto, shows and plays the orchestra and the piano, and lets the orchestra follow a microphone or a recording of a pianist.

- **Python runs next to the app.** The app sends sound to `tracker.live` in blocks of 50 ms and gets back where the orchestra should be and how fast it should play. So live and training use the same code (gap 8). A block takes about 12 ms for a movement of 13 minutes. Rust and ONNX can come later.
- **Separation**: BS-RoFormer SW, made by others for pop music, works surprisingly well. On a mix of solo piano with a real orchestra both parts came out at 14.4 dB. In the orchestral opening of Chopin 2 the piano part is about 100 dB softer than the mix. On the Intel graphics chip, through OpenVINO, it takes about the duration of the recording; on the processor about three times as long.
- **Its licence is unclear, possibly non-commercial.** It must be cleared or replaced before Symphora is distributed.
- **Rests**: DTW also matches silence with silence, so during a tutti every place in it stays possible, and the first notes of the soloist decide. The orchestra leads while the piano rests, waits just after an expected entry if nobody comes, and waits when the soloist stops in the middle of a solo.
- **Last notes** (Tim, 2027-01-02): after the first solo of the Romance the orchestra kept waiting, as the last note, the pedal or the room was still above the silence threshold. Now it goes on once the last note before a rest has been struck and nothing new follows for a second, however long that note sounds, or however soon it is released.
- **Silence** (Tim, 2027-01-02): there was a fixed limit of -50 dB. With a soft microphone it missed 21-61% of the playing. Now a note counts when three tones are 12 dB above the background, which is learned for every note apart from the softest moments of the last 20 seconds (`tracker.silence`). On parts of three concertos, with soft microphones, noise and hum, it missed 0-6% and was not fooled by the room. A fixed limit can still be chosen. If notes are heard but too softly while the orchestra waits, the app says so.
- **Sessions** (Tim, 2027-01-02): `tracker.live` keeps the sound and all decisions of the last five sessions in `data/sessions/`, so that a problem can be replayed exactly (`tracker.sessions`) and a fix tested on it. They stay on this computer. A setting shows a large button to report strange behaviour while playing; an explanation can be added but is not needed; reported sessions are kept until they are handled.
- **Waiting** (Tim, 2027-01-01): in the Romance of Chopin 1 the orchestra holds a chord into the entry of the piano. A late entry made it fade out at once and then be loud again. Now a waiting orchestra holds its notes, which die away in 4 seconds, and comes back gently in 1.5 seconds at most.
- **Stretching** (Tim, 2027-01-01): slow playing sounded unnatural with WSOLA, which repeats pieces of sound. The accompanist now uses a phase vocoder (`Sustainer`, `tracker.stretch`). On four passages of that Romance, at 0.5 to 0.85 of the speed, the spectrum was 27-48% closer to that of the recording. The annotation tool keeps WSOLA. Rubber Band or Signalsmith Stretch may be better still.
- **Cadenzas**: a solo between two rests in which the orchestra is nearly silent. If it does not sound like the one in the recording, the orchestra comes in after one second of silence, so about a second late; the soloist can also cue it with a key. Hearing the final trill would be better. The threshold separates the two known cadenzas from other solos only narrowly in one of the recordings.
- **Tuning** (Tim, 2026-12-31): the orchestra takes over the tuning of the soloist. The two Mozart recordings are 31 cents apart, almost a third of a semitone, and constant throughout. `tracker.tuning` measures the partials of both pianos. For a recording that is done beforehand; with a microphone it takes about four seconds of playing, after which the orchestra slides to it. This works up to half a semitone; historical pitch, a whole semitone lower, does not.

Whole first movements, exactly as it would go live, while the piano plays:

| | Typical error | Within 100 ms | Within 300 ms |
|---|---|---|---|
| Mozart 12, orchestra A follows pianist B | 0.07 s | 67% | 96% |
| Mozart 12, orchestra B follows pianist A | 0.07 s | 68% | 96% |
| Chopin 2, orchestra follows the soloist of the two-piano recording | 0.08 s | 59% | 93% |
| Chopin 2, the second piano follows the soloist with orchestra | 0.08 s | 57% | 93% |

- The models had not been trained on concertos. Every entry after a tutti was found.
- Judged against an offline alignment of the mixes, exact to 0.1 s at best. Cadenzas are not judged.
- In the two-piano recording, the soloist was split off with the other recording as a guide (`tracker.guided`), as timbre cannot tell two pianos apart. Its Chopin numbers are therefore somewhat flattered.
- A recorded soloist does not listen to the orchestra. Where the tuttis differ in length, the orchestra waits or jumps at the entry, which would not happen with a real one.
- **Not tested yet**: a real microphone, with its noise, room and delay, and a soloist who reacts. With loudspeakers the microphone would also hear the orchestra; use headphones for now.
- **Look** (Tim, 2027-01-01): the first screen had too many buttons and too much blue. Now the piece, the input and the output are menus at the top, each track has its own controls and can be folded, settings are in a side panel that is closed at first, and only the next thing to do stands out. `Look` holds its colours and controls; the annotation tool keeps its own.

## Annotation tool (first version, 2026-12-29)

Requirements from Tim: load several tracks of one piece easily, mark start and end intuitively, and compare two annotated tracks by eye and ear, adding and dragging marks where the alignment is not good enough.

- A **mark** is a moment in the music and belongs to the piece; each track stores only the second at which it is heard. Two tracks are aligned linearly between the marks they share.
- One track per piece is the **reference**. It is always shown, on top, and its time is the time axis. Any number of other tracks can be shown below it, each drawn stretched onto the reference (Tim, 2026-12-30). One track at a time is **active**: marks are only placed, moved, cleared or estimated there, and it is heard with or without the reference, at unchanged pitch. The played sound can be about 12 ms off, so judge finer detail by the waveform.
- A mark that a track still lacks is shown dashed where it is expected; it counts only once a human places or accepts it.
- Clearing marks takes them out of one track only, where they turn dashed again; deleting a mark from all tracks is a separate action.
- **Estimating marks**: marking by hand took too long, so the marks of the active track are estimated from the reference with dynamic time warping, for everything between start and end or for a selected part (then anchored at the nearest shared marks around it). The marks of the reference never change. This is an offline aid; it does not reopen the decision against a DTW tracker.
- **Doubt**: a whole-track estimate also goes through every other track with a start and end, and through a second set of features. The middle answer is used; marks on which these differ by more than 60 ms are flagged `doubtful` in the JSON until a human moves or accepts them. Leave doubtful marks out of training rather than requiring that every mark is perfect.
- **Placing marks automatically**: one alignment run compares the reference with every other track that has a start and end. Marks go on as few detected notes as keep linear interpolation within a chosen tolerance (50, 100 or 200 ms) in every track, so free playing gets more marks. It replaces all marks between start and end. A track gets no mark where it could not be matched; longer parts like that are saved as `unmatched`, shown as orange bands and left for a human to check. Running it repeatedly was considered and dropped: the alignment does not depend on the marks (Tim, 2026-12-30). See "Training data from automatic marks".
- **Measured accuracy** (2026-12-30): on synthesized audio of 5 pianists in each of 4 slow Chopin pieces from ASAP, the typical error at beats with a note was 5-13 ms; 0.1-6.5% were more than 100 ms off, mostly in dense figuration. The doubt flag catches only part of those, so it is a guide and not a guarantee. On the nocturne: 4-13 of 74 marks in doubt per recording.
- A mark added in the reference is placed only there; other tracks show a dashed suggestion until it is estimated or placed. A mark added in another track is also placed in the reference, by linear interpolation. Until corrected, that one carries little information.
- Each track can be flagged as **done**, as a reminder for the annotator. Automatic placement refuses to run while a track is done.
- The **measure** of a mark is optional. The tracker needs only the correspondence between tracks; measures are for people, and can be filled in later. A standstill is two marks with the same measure.
- Imported recordings are decoded once to `data/training/annotated/<piece>/<track>.wav`, and times refer to that file. MP3 decoders disagree by tens of milliseconds about where a recording begins, so the Python code must read the same WAV. The original downloads are kept by hand in `data/raw/<piece>/`.
- Annotations are saved after every change to `annotations/<piece>.json`.

### Training data from automatic marks (Tim, 2026-12-30)

- The training set is made with automatic placement only. Orange (unmatched) parts are left out instead of corrected by hand; what remains is enough for the tracker, which only sees a bounded stretch of live audio. On the nocturne the orange parts are 11-18% of each recording, at most 8.6 s long.
- The manual tools stay, for difficult ritenutos and cadenzas later. A part that a human has corrected and accepted is no longer orange, and counts for training again.
- For a pair of tracks without the reference, leave out the orange parts of both.
- **[proposal]** Leave these parts out of the error that is trained on, but still play their audio to the LSTM. Cutting them out would leave many fragments of a few seconds, too short to learn to use its memory.
- **[proposal]** Report how much of each kind of passage is left out. Fast figuration and very free playing are left out most, so scores say little about them; check a few such passages by hand for the test pianist.

## Repository structure [proposal]

| Folder | Contents | When |
|---|---|---|
| `core` | Pure Kotlin: musical positions, time maps, annotation format, later the follower | Now |
| `desktop` | Compose app: first the annotation tool, later the accompanist | Now |
| `ml` | Python: features, synthetic data, tracker, evaluation, export | Milestone 2 |
| `annotations` | Annotation JSON, committed: small and costly to recreate | Milestone 1 |
| `data` | Recordings, stems, features; ignored by git | Milestone 1 |
| `engine` | Rust audio input, output and stretching | Milestone 6 |
| `android`, `backend` | Only when there is a concrete need | Later |

The annotation tool is Kotlin here, where the chat suggested Python with PySide6. It fits the Kotlin preference, and its waveform, playback and project code carry over into the final app. The modules exchange files, so Python and Kotlin never need to call each other.

## Milestones [proposal]

Each ends in something that can be run and judged.

1. **Annotation tool.** First version built, see "Annotation tool". Done when the 3-5 performances for the first experiment have automatic marks that sound right on a listen-through.
2. **Dataset and evaluation.** Turn annotated pairs into training examples, and replay a recording as if live to report the error in milliseconds and beats, including how often tracking gets lost.
3. **LSTM tracker, offline.** Synthetic data, training, evaluation on unseen pianists. Start with short passages, then add rubato, pauses, repeated themes and full movements while keeping the easy examples. First check that it can learn a single pair by heart, then add data.
4. **Offline accompaniment.** Render the orchestra to a file from the tracked positions and listen. Tests the musical result before any real-time work.
5. **Live tracking display.** Microphone in, position on screen, no accompaniment.
6. **Live accompaniment.** Rust engine, time stretching, follower states: LEADING, FOLLOWING, WAITING, LOST, RESYNCHRONIZING.
7. **Automatic separation** of soloist and orchestra.
8. **Product.** Import workflow, device selection, packaging, possibly Android.

## Open questions

- **Starting repertoire.** Solo piano pieces would avoid needing separated stems, and public datasets such as MAESTRO and ASAP may offer many performances with alignments ready-made (contents and non-commercial terms to be verified). The first experiment uses a short solo piece; which one, and from which recordings?
- **MIDI-derived labels.** Those datasets' alignments come from MIDI. Is that acceptable for training labels only, with the product staying audio-only?
- **Concerto source.** Where do clean solo and orchestra tracks for Chopin 2 come from before separation exists?
- **Ambition.** Personal tool, open source or commercial? Decides which licences and datasets are usable.
- **Platforms.** Windows only at first, or also macOS and Linux?

## Further reading named in the chat (not yet reviewed)

ACCompanion (JKU Linz, IJCAI): an accompanist working on MIDI. Cross-Version Audio Representation Learning (AudioLabs Erlangen, 2023). Supervised Contrastive Learning from Weakly-Labeled Audio Segments (ICML 2025).
