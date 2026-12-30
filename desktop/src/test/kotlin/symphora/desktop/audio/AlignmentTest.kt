package symphora.desktop.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class AlignmentTest {
    /** Decaying notes with overtones; [detune] in semitones. */
    private fun play(notes: List<Pair<Double, Int>>, seconds: Double, detune: Double, loudness: Double): ShortArray {
        val sound = DoubleArray((seconds * RATE).toInt())
        for ((start, pitch) in notes) {
            val frequency = 440 * 2.0.pow((pitch + detune - 69) / 12)
            val from = (start * RATE).toInt()
            for (i in from until minOf(from + 2 * RATE, sound.size)) {
                val t = (i - from).toDouble() / RATE
                for (h in 1..4) sound[i] += loudness * exp(-3 * t) * sin(2 * PI * frequency * h * t) / h
            }
        }
        return ShortArray(sound.size) { sound[it].coerceIn(-32000.0, 32000.0).toInt().toShort() }
    }

    @Test
    fun `finds the notes of a freer, detuned and softer performance`() {
        val random = Random(1)
        val pitches = List(60) { listOf(57, 59, 60, 62, 64, 65, 68, 69, 71, 72).random(random) }
        val first = pitches.indices.map { 1.0 + it * 0.4 }
        var time = 2.0
        // Rubato between 0.25 and 0.6 s per note, with a fermata on note 30.
        val second = pitches.indices.map { time.also { _ -> time += if (it == 30) 2.5 else random.nextDouble(0.25, 0.6) } }
        val a = play(first.zip(pitches), first.last() + 3, 0.0, 6000.0)
        val b = play(second.zip(pitches), second.last() + 3, 0.3, 2000.0)
        val map = align(a, first.first()..first.last(), b, second.first()..second.last())
        val errors = first.indices.map { abs(map(first[it]) - second[it]) }
        assertTrue(errors.sorted()[errors.size / 2] < 0.02, "median ${errors.sorted()[errors.size / 2]}")
        assertTrue(errors.max() < 0.08, "errors $errors")
    }

    @Test
    fun `keeps the given ends and survives silence and tiny parts`() {
        val silence = ShortArray(5 * RATE)
        val map = align(silence, 1.0..3.0, silence, 0.5..4.5)
        assertEquals(0.5, map(1.0), 1e-9)
        assertEquals(4.5, map(3.0), 1e-9)
        assertEquals(1.01, align(silence, 1.0..1.02, silence, 1.0..1.02)(1.01), 1e-9)
    }
}
