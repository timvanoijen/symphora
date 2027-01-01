package symphora.desktop.audio

import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import javax.sound.sampled.AudioFileFormat
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioInputStream
import javax.sound.sampled.AudioSystem
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AudioTest {
    private fun sine(seconds: Double, frequency: Double = 440.0) =
        ShortArray((seconds * RATE).toInt()) { (12000 * sin(2 * PI * frequency * it / RATE)).toInt().toShort() }

    private fun stretch(samples: ShortArray, blocks: Int, timeAt: (Double) -> Double): FloatArray {
        val stretcher = Stretcher(samples)
        val block = FloatArray(Stretcher.HOP)
        return FloatArray(blocks * Stretcher.HOP).also { all ->
            repeat(blocks) {
                stretcher.next(timeAt(it * Stretcher.HOP.toDouble() / RATE), block)
                block.copyInto(all, it * Stretcher.HOP)
            }
        }
    }

    @Test
    fun `normal speed leaves the sound unchanged`() {
        val samples = sine(1.0)
        val output = stretch(samples, 20) { it }
        for (i in Stretcher.HOP until output.size) assertEquals(samples[i] / 32768f, output[i], 1e-4f)
    }

    @Test
    fun `a different speed keeps pitch and loudness`() {
        for (speed in listOf(0.5, 0.8, 1.3)) {
            val output = stretch(sine(4.0), 80) { it * speed }
            val steady = output.drop(Stretcher.HOP)
            val crossings = steady.zipWithNext().count { (a, b) -> a < 0 && b >= 0 }
            assertEquals(440.0, crossings / (steady.size.toDouble() / RATE), 5.0, "speed $speed")
            val quietest = steady.chunked(400).filter { it.size == 400 }.minOf { chunk -> chunk.maxOf { abs(it) } }
            assertTrue(quietest > 0.3f, "drops to $quietest at speed $speed")
        }
    }

    @Test
    fun `a stretched onset sounds on time`() {
        val samples = sine(4.0).also { it.fill(0, 0, 2 * RATE) }
        for (speed in listOf(0.7, 1.25)) {
            val onset = stretch(samples, 140) { it * speed }.indexOfFirst { abs(it) > 0.1f }.toDouble() / RATE
            assertEquals(2.0 / speed, onset, 0.025, "speed $speed")
        }
    }

    /** Like [stretch], with the other method, which is meant for long notes. */
    private fun sustain(samples: ShortArray, blocks: Int, speed: Double, from: Double = 0.0, pitch: Double = 1.0): FloatArray {
        val sustainer = Sustainer(samples)
        val block = FloatArray(Sustainer.HOP)
        return FloatArray(blocks * Sustainer.HOP).also { all ->
            repeat(blocks) {
                sustainer.next(from + it * Sustainer.HOP.toDouble() / RATE * speed, speed, block, pitch)
                block.copyInto(all, it * Sustainer.HOP)
            }
        }
    }

    @Test
    fun `sustaining at normal speed leaves the sound unchanged`() {
        val samples = sine(1.0)
        val output = sustain(samples, 20, 1.0, from = 0.2)
        for (i in output.indices) assertEquals(samples[i + RATE / 5] / 32768f, output[i], 2e-3f)
    }

    @Test
    fun `long notes stay steady at any speed, even standing still`() {
        for (speed in listOf(0.0, 0.5, 0.8, 1.3)) for (pitch in listOf(1.0, 1.02)) {
            val output = sustain(sine(4.0), 80, speed, from = 0.5, pitch = pitch).toList()
            val crossings = output.zipWithNext().count { (a, b) -> a < 0 && b >= 0 }
            assertEquals(440.0 * pitch, crossings / (output.size.toDouble() / RATE), 2.0, "speed $speed")
            val peaks = output.chunked(400).filter { it.size == 400 }.map { chunk -> chunk.maxOf { abs(it) } }
            assertTrue(peaks.min() > 0.33f && peaks.max() < 0.4f, "${peaks.min()} to ${peaks.max()} at speed $speed")
        }
    }

    @Test
    fun `a sustained onset sounds on time`() {
        val samples = sine(4.0).also { it.fill(0, 0, 2 * RATE) }
        for (speed in listOf(0.7, 1.25)) {
            val onset = sustain(samples, 140, speed).indexOfFirst { abs(it) > 0.1f }.toDouble() / RATE
            assertEquals(2.0 / speed, onset, 0.03, "speed $speed")
        }
    }

    @Test
    fun `looping returns to the start of the loop`() {
        val course = Course(start = 5.5, end = 100.0, loop = 5.0..6.0, speed = 0.5)
        assertEquals(5.75, course.timeAt(RATE / 2L), 1e-9)
        assertEquals(5.25, course.timeAt(RATE * 3L / 2), 1e-9)
        assertTrue(!course.isOver(RATE * 1000L))
    }

    @Test
    fun `extremes agree at every zoom level`() {
        val samples = ShortArray(RATE * 20).also { it[RATE * 10] = 16384; it[RATE * 10 + 1] = -8192 }
        val clip = Clip(samples)
        for (width in listOf(0.001, 0.02, 0.5, 5.0, 9.0)) {
            val range = clip.extremes(10.0 - width / 2, 10.0 + width / 2)!!
            assertEquals(0.5f, range.endInclusive, "width $width")
            assertEquals(-0.25f, range.start, "width $width")
        }
        assertNull(clip.extremes(-2.0, -1.0))
        assertNull(clip.extremes(21.0, 22.0))
    }

    @Test
    fun `converts 24-bit stereo at another rate`() {
        val folder = Files.createTempDirectory("symphora").toFile()
        try {
            val format = AudioFormat(48000f, 24, 2, true, false)
            val source = File(folder, "source.wav")
            val bytes = ByteArray(3 * 48000 * 6)
            for (frame in 24000 until 48000) for (c in 0..1) bytes[(frame * 2 + c) * 3 + 2] = 32
            AudioSystem.write(AudioInputStream(ByteArrayInputStream(bytes), format, 3 * 48000), AudioFileFormat.Type.WAVE, source)
            val target = File(folder, "new/target.wav")
            convertToWav(source, target)
            val samples = loadMono(target)
            assertEquals(3 * RATE, samples.size)
            assertEquals(RATE / 2, samples.indexOfFirst { it > 4000 }, "onset")
            assertContentEquals(arrayOf("target.wav"), target.parentFile.list())
        } finally {
            folder.deleteRecursively()
        }
    }

    @Test
    fun `mp3 and flac decoders are installed`() {
        val readers = java.util.ServiceLoader.load(javax.sound.sampled.spi.AudioFileReader::class.java).map { it.javaClass.name }
        assertTrue(readers.any { "mpeg" in it }, "$readers")
        assertTrue(readers.any { "flac" in it }, "$readers")
    }
}
