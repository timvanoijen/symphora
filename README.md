# Symphora

A virtual orchestra that listens to a soloist and follows their playing.

- **Accompanist**: plays the orchestra of a recorded concerto along with you. Described below.
- **Annotation tool**: `./gradlew :desktop:run`, to mark matching moments in recordings of the same piece.
- **Training**: see [ml/README.md](ml/README.md).
- **Ideas, decisions and results**: see [docs/plan.md](docs/plan.md).

## Playing with the accompanist

```
./gradlew :desktop:accompany        # in PowerShell: .\gradlew.bat :desktop:accompany
```

It needs the Python part and a trained model, see [ml/README.md](ml/README.md).

1. Choose a recording with orchestra on the left, or add one. A new recording is first separated into piano and orchestra. That is needed once, and can take several times as long as the recording.
2. Choose your piano or microphone under **The soloist**, and your headphones under **Play sound on**. The app remembers both.
3. Click in a waveform to choose where to start, and press **Accompany me**.

| Key | |
|---|---|
| Enter | Start or stop the accompaniment |
| Space | Listen to the recording, or stop |
| C | Bring the orchestra in now, for instance after a cadenza |
| Home | Back to the beginning |

## Silence detection

The app must know whether you are playing: the orchestra waits for your entry, and plays on by itself when you rest.

- **Automatic (the default).** The app keeps learning how your room sounds, for every note apart. You are playing when several tones stand out clearly above that. So there is nothing to set, also with a soft microphone or some noise.
- **Fixed limit.** Turn off **Notice by itself when you play** in the settings, and choose a limit with **Silence below**. All softer sound is ignored. Keep it above the noise of the room and below your softest playing.

The choice and the limit are remembered for each input. If the orchestra waits and hears notes that are too soft to follow, the app says "I hear you, but too softly: turn up the microphone".

With a soft microphone in a noisy room, a very quiet entry may be noticed a little late. Turning up the microphone helps.

## Connecting your piano

Two things matter:

- **The app must hear your piano, and not the orchestra.** So use headphones, not loudspeakers.
- **You should hear your piano directly, not through the app.** The app does not play a live input back, because it would come too late.

| Set-up | You need | Works with |
|---|---|---|
| A. Audio interface | For example a Behringer UMC22 | Any piano with a line or headphone output |
| B. One USB cable | A piano with USB audio | Some digital pianos |
| C. Microphone | Nothing but the laptop and headphones | Any piano, also acoustic |

In A and B the app hears no sounds from the room, which makes following easier.

### A. Audio interface

```
piano ── line out ──► interface ── USB ──► laptop (the app follows you)
                          ▲                   │
                          └──── orchestra ────┘
                          │
                          └──► headphones: your piano + the orchestra
```

1. Connect the piano's output to a line input of the interface. On the UMC22 that is input 1; input 2 is meant for guitars. Use **L/Mono** if the piano has it, otherwise its headphone socket.
2. Plug your headphones into the interface, and turn on **Direct Monitor**. You then hear your piano without delay.
3. Set the gain so that your loudest playing just does not light the clip light. Turn unused inputs down.
4. Choose the interface in the app, both under **The soloist** and **Play sound on**. Windows may call it something like "USB Audio CODEC".

Close Ableton and similar programs first: they can keep the interface to themselves.

### B. One USB cable

The cable carries sound both ways, and the piano mixes the orchestra with your playing.

1. Connect the piano's **USB COMPUTER** port to the laptop. It is usually the almost square type, USB-B.
2. Plug your headphones into the piano.
3. Choose the piano in the app, both under **The soloist** and **Play sound on**.

This needs USB *audio*; many pianos only have USB MIDI, which sends keys but no sound. Roland lists audio for the FP-30X, FP-60X and FP-90X. If the piano is not in the lists, it may need a driver from its maker.

Some pianos send the sound of the laptop back to it. Then the app hears the orchestra too, see the check below.

### C. Microphone

Let the piano sound in the room, and wear headphones connected to the laptop, preferably open ones or over one ear. Choose the microphone under **The soloist**.

### Check it

Press **Accompany me** at the start of an orchestral introduction and do not play. The lane **You** must stay empty. Then play: bars should appear.

| Problem | Try |
|---|---|
| A device is not in the list | Connect it and press **Refresh** |
| Bars appear while you do not play | The input hears the orchestra or the room. Use headphones, and see [Silence detection](#silence-detection) |
| The app says "I hear you, but too softly" | Turn up the gain or the microphone |
| Soft playing is not noticed | The same, and see [Silence detection](#silence-detection) |
| The orchestra is always late | Raise **Input delay**. If it is always early, lower it |
| The sound comes much too late | Do not use Bluetooth headphones |
| The piano is too loud or too soft | Use the piano's own volume or the gain, and the **Volume** of the orchestra in its lane |

Only part of this has been tested: the app with recordings as soloist. Set-ups A, B and C have not been tried with a real player yet.
