package symphora.desktop.audio

import kotlin.concurrent.thread

/** One recording in the mix. [timeAt] converts time on the shared time axis to time in the recording. */
class Voice(clip: Clip, val left: () -> Float, val right: () -> Float, val timeAt: (Double) -> Double, val gain: Float = clip.gain) {
    val stretcher = Stretcher(clip.samples)
    val leftRamp = Ramp()
    val rightRamp = Ramp()
}

/** A loudness that glides to each new value within one block, because a sudden change is heard as a click. */
class Ramp {
    private var from = Float.NaN
    private var to = Float.NaN

    fun towards(loudness: Float) {
        from = if (to.isNaN()) loudness else to
        to = loudness
    }

    fun at(index: Int) = from + (to - from) * index / Stretcher.HOP
}

/** Where playback is on the time axis: from [start] to [end], or round and round between [loop]'s ends. */
class Course(val start: Double, val end: Double, val loop: ClosedRange<Double>?, val speed: Double) {
    fun timeAt(frame: Long): Double {
        val time = start + frame * speed / RATE
        if (loop == null || time < loop.endInclusive) return time
        return loop.start + (time - loop.start) % (loop.endInclusive - loop.start)
    }

    fun isOver(frame: Long) = loop == null && timeAt(frame) >= end
}

/** Renders the next block of interleaved stereo samples, [Stretcher.HOP] frames from [frame]. */
fun mix(voices: List<Voice>, course: Course, frame: Long, output: FloatArray, scratch: FloatArray) {
    output.fill(0f)
    for (voice in voices) {
        voice.stretcher.next(voice.timeAt(course.timeAt(frame)), scratch)
        voice.leftRamp.towards(voice.gain * voice.left())
        voice.rightRamp.towards(voice.gain * voice.right())
        for (i in 0 until Stretcher.HOP) {
            output[2 * i] += scratch[i] * voice.leftRamp.at(i)
            output[2 * i + 1] += scratch[i] * voice.rightRamp.at(i)
        }
    }
}

class Player {
    private class Session(val course: Course) {
        @Volatile var cancelled = false
        @Volatile var finished = false
        @Volatile var failure: Exception? = null
        @Volatile var position = course.start
    }

    private var session: Session? = null

    val isPlaying: Boolean get() = session?.finished == false
    val failure: Exception? get() = session?.failure

    /** Time on the shared axis that is audible now, or null when nothing was played since [stop]. */
    val position: Double? get() = session?.position

    fun play(voices: List<Voice>, course: Course, output: Output = Output.standard) {
        stop()
        val current = Session(course)
        session = current
        thread(name = "playback", isDaemon = true) {
            try {
                run(voices, current, output)
            } catch (e: Exception) {
                current.failure = e
            } finally {
                current.finished = true
            }
        }
    }

    fun stop() {
        session?.cancelled = true
        session = null
    }

    private fun run(voices: List<Voice>, session: Session, output: Output) {
        output.line().use { line ->
            line.open(Output.format, 4 * BLOCKS_BUFFERED * Stretcher.HOP)
            line.start()
            val mixed = FloatArray(2 * Stretcher.HOP)
            val scratch = FloatArray(Stretcher.HOP)
            val bytes = ByteArray(4 * Stretcher.HOP)
            var frame = 0L
            while (!session.cancelled && !session.course.isOver(frame)) {
                mix(voices, session.course, frame, mixed, scratch)
                for (i in mixed.indices) {
                    val value = (mixed[i] * 32767).toInt().coerceIn(-32768, 32767)
                    bytes[2 * i] = value.toByte()
                    bytes[2 * i + 1] = (value shr 8).toByte()
                }
                line.write(bytes, 0, bytes.size)
                frame += Stretcher.HOP
                session.position = session.course.timeAt(line.longFramePosition)
            }
            if (!session.cancelled) line.drain()
            line.stop()
        }
    }

    private companion object {
        const val BLOCKS_BUFFERED = 4
    }
}
