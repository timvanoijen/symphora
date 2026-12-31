package symphora.desktop.accompanist

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import kotlin.math.hypot
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import symphora.desktop.audio.Clip
import symphora.desktop.audio.Course
import symphora.desktop.audio.Player
import symphora.desktop.audio.RATE
import symphora.desktop.audio.Voice
import symphora.desktop.audio.convertToWav
import symphora.desktop.audio.loadMono

/** Which parts of the recording are heard. */
enum class Hearing(val label: String, val orchestra: Boolean, val piano: Boolean) {
    ORCHESTRA("Orchestra", true, false), PIANO("Piano", false, true), BOTH("Both", true, true), SOLOIST("Only the soloist", false, false)
}

/** A moment of the live playing: when in the recording, and how loud from 0 to 1. */
class Heard(val time: Double, val level: Float)

/** All state and actions of the accompanist. Everything runs on the UI thread, except where noted. */
class Accompanist(val files: ConcertFiles, private val scope: CoroutineScope, private val python: Python = Python(files.folder)) {
    private val player = Player()

    var concerts by mutableStateOf(files.list())
        private set
    var concert by mutableStateOf<String?>(null)
        private set
    var orchestra by mutableStateOf<Clip?>(null)
        private set
    var piano by mutableStateOf<Clip?>(null)
        private set
    var rests by mutableStateOf<List<ClosedRange<Double>>>(emptyList())
        private set
    var message by mutableStateOf<String?>(null)
        private set

    /** What is being done, with how much of it is finished, if known. */
    var busy by mutableStateOf<Pair<String, Double?>?>(null)
        private set
    private var separation: Separation? = null
    val isSeparating get() = separation != null

    var hearing by mutableStateOf(Hearing.BOTH)
    var hearSoloist by mutableStateOf(true)

    /** Whether the orchestra takes over the tuning of the soloist. */
    var inTune by mutableStateOf(true)

    /** Volume of everything, 0 to 1. */
    var volume by mutableStateOf(1f)

    var start by mutableStateOf(0.0)
        private set
    var playhead by mutableStateOf(0.0)
        private set
    var viewStart by mutableStateOf(0.0)
        private set
    var pixelsPerSecond by mutableStateOf(1.0)
        private set
    private var viewWidth = 1000
    val duration get() = orchestra?.duration ?: 0.0
    val visibleSeconds get() = viewWidth / pixelsPerSecond

    var inputs by mutableStateOf<List<SoloInput>>(emptyList())
        private set
    var input by mutableStateOf<SoloInput?>(null)
        private set

    /** Softer sound than this, in decibels, counts as silence. */
    var threshold by mutableStateOf(-50.0)
        private set

    /** Extra milliseconds that sound takes to get from the instrument to the app. */
    var delay by mutableStateOf(60)
        private set

    private var follower by mutableStateOf<FollowerProcess?>(null)
    var isTrackerReady by mutableStateOf(false)
        private set
    private var duet: Duet? = null
    var isPlaying by mutableStateOf(false)
        private set
    var isAccompanying by mutableStateOf(false)
        private set
    var decision by mutableStateOf<Decision?>(null)
        private set
    val soloist = mutableStateListOf<Heard>()

    /** The moment in the soloist's recording that belongs to [time], as far as can be told. */
    fun soloTime(time: Double): Double {
        val last = soloist.lastOrNull() ?: return time - start
        val played = soloist.size * FollowerProcess.BLOCK / RATE.toDouble()
        // What is still to come is expected at normal speed.
        return played + time - last.time
    }

    init {
        findInputs()
    }

    fun findInputs() {
        val recordings = inputs.filterIsInstance<SoloInput.Recording>()
        scope.launch {
            val devices = withContext(Dispatchers.IO) { SoloInput.devices() }
            inputs = devices + recordings
            val same = inputs.firstOrNull { it.name == input?.name }
            input = same ?: inputs.firstOrNull()
        }
    }

    fun choose(input: SoloInput) {
        stop()
        soloist.clear()
        this.input = input
        if (input !is SoloInput.Recording && hearing == Hearing.SOLOIST) hearing = Hearing.BOTH
    }

    /** Uses a recording of a pianist as if it were played live. */
    fun addSoloRecording(file: File) {
        scope.launch {
            attempt("Reading ${file.name}") {
                val samples = withContext(Dispatchers.IO) {
                    val wav = File.createTempFile("symphora", ".wav")
                    try {
                        convertToWav(file, wav)
                        loadMono(wav)
                    } finally {
                        wav.delete()
                    }
                }
                val recording = withContext(Dispatchers.IO) { SoloInput.Recording(file.name, Clip(samples), python.tuningOf(file)) }
                inputs = inputs.filter { it.name != file.name } + recording
                choose(recording)
            }
        }
    }

    private suspend fun attempt(what: String, work: suspend () -> Unit) {
        busy = what to null
        message = null
        try {
            work()
        } catch (e: Exception) {
            message = "$what failed: ${e.message}"
        } finally {
            busy = null
        }
    }

    fun open(name: String) {
        if (isSeparating) return
        close()
        concert = name
        if (!files.isSeparated(name)) return
        scope.launch {
            attempt("Opening $name") {
                val (strings, keys) = withContext(Dispatchers.IO) {
                    Clip(loadMono(files.orchestra(name))) to Clip(loadMono(files.piano(name)))
                }
                orchestra = strings
                piano = keys
                pixelsPerSecond = viewWidth / strings.duration
                startTracker(name)
            }
        }
    }

    private fun startTracker(name: String) {
        message = python.obstacle
        if (python.obstacle != null) return
        follower = FollowerProcess(
            python, files.of(name),
            onReady = { found ->
                scope.launch {
                    if (concert == name) {
                        rests = found
                        isTrackerReady = true
                    }
                }
            },
            onFailure = { problem ->
                scope.launch {
                    if (concert == name) {
                        stop()
                        message = problem
                        isTrackerReady = false
                    }
                }
            },
        )
    }

    /** Adds a recording with orchestra and starts to separate it, which takes long. */
    fun add(recording: File) {
        if (isSeparating) return
        val name = files.newName(recording)
        separate(name, recording)
    }

    /** Goes on with a separation that was stopped. */
    fun continueSeparating() = concert?.let { separate(it, files.mix(it)) }

    private fun separate(name: String, recording: File) {
        message = python.obstacle
        if (python.obstacle != null) return
        close()
        concert = name
        busy = "Preparing to separate" to null
        separation = Separation(
            python, recording, files.of(name),
            onProgress = { what, share -> scope.launch { if (isSeparating) busy = what to share } },
            onEnd = { problem ->
                scope.launch {
                    separation = null
                    busy = null
                    concerts = files.list()
                    message = problem
                    if (problem == null && files.isSeparated(name)) open(name)
                }
            },
        )
    }

    fun stopSeparating() {
        separation?.cancel()
    }

    // Playing

    /** How loud the parts have to be for a pleasant total, the same for both, so that they stay in balance. */
    private val balance: Float
        get() {
            val both = listOfNotNull(orchestra, piano)
            val loudness = hypot(0.1f / (both.getOrNull(0)?.gain ?: 1f), 0.1f / (both.getOrNull(1)?.gain ?: 1f))
            val peak = both.sumOf { it.peak.toDouble() }.toFloat()
            return minOf(0.1f / loudness, 0.95f / peak.coerceAtLeast(0.01f))
        }

    fun togglePlay() = if (isPlaying || isAccompanying) stop() else listen()

    /** Plays the recording itself from the starting point. */
    fun listen() {
        val strings = orchestra ?: return
        val keys = piano ?: return
        stop()
        val gain = balance
        val loudStrings = { if (hearing.orchestra) volume else 0f }
        val loudKeys = { if (hearing.piano) volume else 0f }
        // The recording of the soloist begins at the starting point. It is not in time with the others.
        val solo = (input as? SoloInput.Recording)?.let { recording ->
            val loud = { if (hearing == Hearing.SOLOIST) volume else 0f }
            Voice(recording.clip, loud, loud, { it - start }, gain * recording.clip.gain / keys.gain)
        }
        player.play(
            listOfNotNull(Voice(strings, loudStrings, loudStrings, { it }, gain), Voice(keys, loudKeys, loudKeys, { it }, gain), solo),
            Course(start, duration, null, 1.0),
        )
        isPlaying = true
    }

    /** Why playing along is impossible now, or null. */
    val accompanyObstacle: String?
        get() = when {
            orchestra == null -> "Open a recording with orchestra first"
            follower == null || !isTrackerReady -> "The tracker is getting ready"
            input == null -> "Choose an input first"
            else -> null
        }

    /** The orchestra plays along with the soloist, from the starting point. */
    fun accompany() {
        if (accompanyObstacle != null) return
        val strings = orchestra ?: return
        val keys = piano ?: return
        val source = input ?: return
        stop()
        message = null
        soloist.clear()
        val gain = balance
        // As loud as the piano in the recording would be.
        val soloGain = (source as? SoloInput.Recording)?.let { gain * it.clip.gain / keys.gain } ?: 0f
        val loudness = Loudness(
            orchestra = { if (hearing.orchestra) gain * volume else 0f },
            piano = { if (hearing.piano) gain * volume else 0f },
            soloist = { if (hearSoloist) soloGain * volume else 0f },
        )
        if (hearing == Hearing.BOTH) hearing = Hearing.ORCHESTRA
        duet = Duet(strings, keys, source, follower!!, start, threshold, { inTune }, loudness, { delay / 1000.0 }).also {
            it.onDecision = { made ->
                scope.launch {
                    if (isAccompanying) {
                        decision = made
                        soloist += Heard(made.soloist, ((made.level + 60) / 60).toFloat().coerceIn(0f, 1f))
                    }
                }
            }
            it.begin()
        }
        isAccompanying = true
    }

    fun stop() {
        player.stop()
        duet?.stop()
        duet = null
        isPlaying = false
        isAccompanying = false
        decision = null
    }

    /** Called for every frame while something plays. */
    fun tick() {
        val running = duet
        val problem = if (running != null) running.failure else player.failure
        val over = if (running != null) running.finished else !player.isPlaying
        (if (running != null) running.position else player.position)?.let { playhead = it.coerceIn(0.0, duration) }
        if (over) {
            stop()
            if (problem != null) message = "Sound does not work: ${problem.message}"
        }
        // Turn the page.
        if (playhead > viewStart + visibleSeconds * 0.97 || playhead < viewStart) moveView(playhead - visibleSeconds * 0.05)
    }

    /** The orchestra comes in now, for instance after a cadenza that is not the one in the recording. */
    fun cue() {
        if (isAccompanying) follower?.cue()
    }

    fun changeThreshold(decibels: Double) {
        threshold = decibels.coerceIn(-80.0, -10.0)
        if (isAccompanying) follower?.setThreshold(threshold)
    }

    fun changeDelay(milliseconds: Int) {
        delay = milliseconds.coerceIn(0, 500)
    }

    // The view

    fun startAt(time: Double) {
        val wasPlaying = isPlaying
        stop()
        start = time.coerceIn(0.0, duration)
        playhead = start
        if (wasPlaying) listen()
    }

    fun resize(width: Int) {
        val wasWhole = visibleSeconds >= duration * 0.999
        viewWidth = width.coerceAtLeast(1)
        if (wasWhole && duration > 0) pixelsPerSecond = viewWidth / duration
        moveView(viewStart)
    }

    fun zoom(factor: Double, around: Double = playhead) {
        if (duration == 0.0) return
        val before = pixelsPerSecond
        pixelsPerSecond = (before * factor).coerceIn(viewWidth / duration, 2000.0)
        moveView(around - (around - viewStart) * before / pixelsPerSecond)
    }

    fun moveView(time: Double) {
        viewStart = time.coerceIn(0.0, maxOf(0.0, duration - visibleSeconds))
    }

    fun close() {
        stop()
        follower?.close()
        follower = null
        isTrackerReady = false
        orchestra = null
        piano = null
        rests = emptyList()
        soloist.clear()
        start = 0.0
        playhead = 0.0
        viewStart = 0.0
        concert = null
        message = null
    }
}
