package symphora.desktop.accompanist

import java.util.concurrent.locks.LockSupport
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.pow
import symphora.desktop.audio.Clip
import symphora.desktop.audio.Output
import symphora.desktop.audio.RATE
import symphora.desktop.audio.Ramp
import symphora.desktop.audio.Sustainer

/** Loudness of each part of what is heard, read again for every block. */
class Loudness(val orchestra: () -> Float, val piano: () -> Float, val soloist: () -> Float)

/**
 * Turns decisions, which come 20 times per second and somewhat late, into the place in the recording
 * that must be played now. [lead] below is how long it takes before what is played is heard.
 */
class Pursuit(start: Double) {
    var position = start
        private set

    /** How fast [position] moves. */
    var speed = 0.0
        private set

    /** 1 while the orchestra plays. While it waits it holds its notes, which slowly die away. */
    var volume = 0f
        private set

    /** True from waiting in the middle of a sound until that sound has come back. */
    private var held = false

    /** Moves on by [seconds] and returns true if there is anything to hear. */
    fun next(decision: Decision?, now: Long, lead: Double, seconds: Double): Boolean {
        if (decision == null) return false
        val playing = decision.speed > STANDSTILL
        if (!playing && volume > 0) held = true
        if (volume == 1f && playing || decision.state == "leading") held = false
        // A decision that is long overdue says nothing about where the soloist is now.
        val age = ((now - decision.time) / 1e9).coerceIn(0.0, 0.5)
        val target = decision.position + decision.speed * (age + lead)
        val error = target - position
        if (abs(error) > JUMP) {
            position = target
            speed = decision.speed
            held = false
        } else {
            speed = (decision.speed + PULL * error).coerceIn(0.0, 3.0)
            position += seconds * speed
        }
        // A held note that has died away must not suddenly be loud again when the soloist enters.
        val change = if (!playing) -seconds / HOLD else seconds / if (held) SWELL else FADE
        volume = (volume + change.toFloat()).coerceIn(0f, 1f)
        return volume > 0
    }

    private companion object {
        const val STANDSTILL = 0.1
        const val FADE = 0.25

        /** Seconds in which a held note dies away, and in which it comes back from silence. As in accompany.py. */
        const val HOLD = 4.0
        const val SWELL = 1.5
        const val JUMP = 1.0
        const val PULL = 3.0
    }
}

/** The orchestra playing along with a soloist, until [stop] or the end of the recording. */
class Duet(
    private val orchestra: Clip,
    private val piano: Clip,
    private val input: SoloInput,
    private val output: Output,
    private val follower: FollowerProcess,
    private val start: Double,
    private val threshold: Double?,
    private val inTune: () -> Boolean,
    private val loudness: Loudness,
    /** Seconds between playing a note and its arrival here, on top of what is known. */
    private val delay: () -> Double,
) {
    @Volatile private var cancelled = false
    @Volatile var finished = false
        private set
    @Volatile var failure: Exception? = null
        private set
    @Volatile var decision: Decision? = null
        private set
    @Volatile var position = start
        private set

    /** Called for every decision, on another thread. */
    @Volatile var onDecision: (Decision) -> Unit = {}

    /** Frames that have been audible so far. */
    @Volatile private var heard = 0L

    fun begin() {
        follower.begin(start, threshold, (input as? SoloInput.Recording)?.tuning) {
            decision = it
            onDecision(it)
        }
        launch("orchestra") { playOrchestra() }
        launch("soloist") { listen() }
    }

    private fun launch(name: String, work: () -> Unit) = thread(name = name, isDaemon = true, priority = Thread.MAX_PRIORITY) {
        try {
            work()
        } catch (e: Exception) {
            if (!cancelled) failure = e
        } finally {
            // One cannot go on without the other.
            finished = true
        }
    }

    fun stop() {
        cancelled = true
    }

    private val isOver get() = cancelled || finished

    private fun listen() {
        when (input) {
            is SoloInput.Device -> input.open().use { line ->
                line.start()
                val block = ByteArray(FollowerProcess.BLOCK * line.format.frameSize)
                while (!isOver) {
                    if (line.read(block, 0, block.size) < block.size) break
                    // What is still waiting in the line was played after this block.
                    val waiting = line.available() / line.format.frameSize / RATE.toDouble()
                    val time = System.nanoTime() - ((waiting + delay()) * 1e9).toLong()
                    follower.hear(if (line.format.channels == 2) toMono(block) else block, time)
                }
            }
            is SoloInput.Recording -> {
                val block = ByteArray(FollowerProcess.BLOCK * 2)
                var next = 0
                // After its end there is silence: the orchestra may still have something to play.
                while (!isOver) {
                    // Only what has been audible has been played.
                    while (!isOver && heard < next + FollowerProcess.BLOCK) LockSupport.parkNanos(2_000_000)
                    for (i in 0 until FollowerProcess.BLOCK) {
                        val value = input.clip.samples.getOrElse(next + i) { 0 }.toInt()
                        block[2 * i] = value.toByte()
                        block[2 * i + 1] = (value shr 8).toByte()
                    }
                    follower.hear(block, System.nanoTime())
                    next += FollowerProcess.BLOCK
                }
            }
        }
    }

    private fun playOrchestra() {
        val hop = Sustainer.HOP
        output.line().use { line ->
            line.open(Output.format, 4 * BLOCKS_BUFFERED * hop)
            line.start()
            val pursuit = Pursuit(start)
            val strings = Sustainer(orchestra.samples)
            val keys = Sustainer(piano.samples)
            val solo = (input as? SoloInput.Recording)?.clip?.samples
            val stringsRamp = Ramp()
            val keysRamp = Ramp()
            val soloRamp = Ramp()
            val scratch = FloatArray(hop)
            val mixed = FloatArray(hop)
            val bytes = ByteArray(4 * hop)
            var cents: Double? = null
            var frame = 0L
            while (!isOver && pursuit.position < orchestra.duration) {
                heard = line.longFramePosition
                val lead = (frame - heard).toDouble() / RATE
                val before = pursuit.volume
                val audible = pursuit.next(decision, System.nanoTime(), lead, hop.toDouble() / RATE)
                // At once at the beginning; what becomes known later slides in.
                val wanted = decision?.tuning?.let { if (inTune()) it else 0.0 }
                if (wanted != null) cents = cents?.let { it + (wanted - it).coerceIn(-SLIDE * hop / RATE, SLIDE * hop / RATE) } ?: wanted
                val pitch = 2.0.pow((cents ?: 0.0) / 1200)
                mixed.fill(0f)
                stringsRamp.towards(loudness.orchestra())
                keysRamp.towards(loudness.piano())
                soloRamp.towards(loudness.soloist())
                if (audible || before > 0) {
                    for ((stretcher, loud) in listOf(strings to stringsRamp, keys to keysRamp)) {
                        stretcher.next(pursuit.position, pursuit.speed, scratch, pitch)
                        for (i in 0 until hop) mixed[i] += scratch[i] * loud.at(i) * (before + (pursuit.volume - before) * i / hop)
                    }
                }
                if (solo != null) {
                    for (i in 0 until hop) mixed[i] += solo.getOrElse((frame + i).toInt()) { 0 } / 32768f * soloRamp.at(i)
                }
                for (i in 0 until hop) {
                    val value = (mixed[i] * 32767).toInt().coerceIn(-32768, 32767)
                    for (side in 0..1) {
                        bytes[4 * i + 2 * side] = value.toByte()
                        bytes[4 * i + 2 * side + 1] = (value shr 8).toByte()
                    }
                }
                line.write(bytes, 0, bytes.size)
                frame += hop
                position = pursuit.position
            }
            line.stop()
        }
    }

    private companion object {
        const val BLOCKS_BUFFERED = 4

        /** Cents per second. */
        const val SLIDE = 15.0
    }
}
