package symphora.desktop.accompanist

import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.PointerButton
import androidx.compose.ui.input.pointer.PointerEventType
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import java.util.concurrent.ConcurrentLinkedQueue
import javax.sound.sampled.AudioFileFormat
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioInputStream
import javax.sound.sampled.AudioSystem
import kotlin.coroutines.CoroutineContext
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import org.junit.jupiter.api.Assumptions.assumeTrue

/** Drives the real screen with a small artificial concerto. Its sound is played at volume 0. */
class AccompanistTest {
    private val folder = Files.createTempDirectory("symphora").toFile()
    private val files = ConcertFiles(folder)
    private val tasks = ConcurrentLinkedQueue<Runnable>()
    private val uiThread = object : CoroutineDispatcher() {
        override fun dispatch(context: CoroutineContext, block: Runnable) {
            tasks += block
        }
    }

    /** Gradle runs tests in the folder of the module. */
    private val repository = File("..").canonicalFile
    private val state = Accompanist(files, CoroutineScope(uiThread), Python(repository)).apply { volume = 0f }
    private val scene = ImageComposeScene(1400, 800) { AccompanistScreen(state, {}, {}) }
    private var clock = 0L

    @AfterTest
    fun cleanUp() {
        state.close()
        scene.close()
        folder.deleteRecursively()
    }

    /** A random but always equal tune with four notes per second, from [from] to [to] seconds. */
    private fun tune(seconds: Double, from: Double, to: Double): FloatArray {
        val random = Random(1)
        val sound = FloatArray((seconds * 44100).toInt())
        for (note in 0 until ((to - from) * 4).toInt()) {
            val pitch = 440 * 2.0.pow((random.nextInt(40, 84) - 69) / 12.0)
            val start = ((from + note / 4.0) * 44100).toInt()
            for (i in 0 until minOf(22050, sound.size - start)) {
                sound[start + i] += (0.2 * exp(-6 * i / 44100.0) * sin(2 * PI * pitch * i / 44100)).toFloat()
            }
        }
        return sound
    }

    private fun save(file: File, sound: FloatArray) {
        file.parentFile.mkdirs()
        val bytes = ByteArray(sound.size * 2)
        for (i in sound.indices) {
            val value = (sound[i] * 32767).toInt()
            bytes[2 * i] = value.toByte()
            bytes[2 * i + 1] = (value shr 8).toByte()
        }
        val format = AudioFormat(44100f, 16, 1, true, false)
        AudioSystem.write(AudioInputStream(ByteArrayInputStream(bytes), format, sound.size.toLong()), AudioFileFormat.Type.WAVE, file)
    }

    /** The piano enters after five seconds. */
    private fun openConcert() {
        val piano = tune(14.0, 5.0, 14.0)
        val orchestra = FloatArray(piano.size) { (0.1 * sin(2 * PI * 220 * it / 44100)).toFloat() }
        save(files.piano("small"), piano)
        save(files.orchestra("small"), orchestra)
        save(files.mix("small"), FloatArray(piano.size) { piano[it] + orchestra[it] })
        state.open("small")
        waitFor("the recording") { state.orchestra != null }
    }

    private fun frame() {
        while (true) (tasks.poll() ?: break).run()
        scene.render(clock.also { clock += 16_000_000 })
    }

    private fun waitFor(what: String, seconds: Int = 40, condition: () -> Boolean) {
        val deadline = System.nanoTime() + seconds * 1_000_000_000L
        while (!condition()) {
            check(System.nanoTime() < deadline) { "Timed out waiting for $what: ${state.message}" }
            Thread.sleep(5)
            frame()
        }
        frame()
    }

    private fun shoot(name: String) {
        val target = File("build/screenshots/$name.png")
        target.parentFile.mkdirs()
        while (true) (tasks.poll() ?: break).run()
        target.writeBytes(assertNotNull(scene.render(clock.also { clock += 16_000_000 }).encodeToData()).bytes)
    }

    @Test
    fun `a click chooses where to start and listening moves on from there`() {
        openConcert()
        val x = 260 + 12 + 0.5f * (1400 - 260 - 24)
        for (type in listOf(PointerEventType.Move, PointerEventType.Press, PointerEventType.Release)) {
            scene.sendPointerEvent(type, Offset(x, 200f), timeMillis = 1000L + type.hashCode() % 10, button = if (type == PointerEventType.Move) null else PointerButton.Primary)
            frame()
        }
        waitFor("the click") { state.start > 0 }
        assertEquals(7.0, state.start, 0.1)
        state.togglePlay()
        waitFor("playback") { state.playhead > 7.5 }
        state.togglePlay()
        assertTrue(!state.isPlaying)
    }

    @Test
    fun `the orchestra leads until the soloist enters and then follows`() {
        assumeTrue(File(repository, "ml/.venv").exists() && File(repository, "data/models/tempo-two-pieces.pt").exists(), "needs the trained models")
        openConcert()
        waitFor("the tracker", 90) { state.isTrackerReady }
        assertTrue(abs(state.rests.first().endInclusive - 5) < 0.2)
        // This soloist enters two seconds early.
        val solo = File(folder, "solo.wav").also { save(it, tune(12.0, 3.0, 12.0)) }
        state.addSoloRecording(solo)
        waitFor("the solo") { state.input is SoloInput.Recording && state.busy == null }
        shoot("accompanist-chosen")
        assertEquals(3.0, state.soloTime(3.0), 0.001)
        state.accompany()
        waitFor("the orchestra to lead") { state.decision?.state == "leading" && state.playhead > 1 }
        waitFor("the entry") { state.decision?.state == "following" }
        waitFor("a few seconds of playing") { (state.decision?.soloist ?: 0.0) > 10 }
        val decision = assertNotNull(state.decision)
        shoot("accompanist")
        assertTrue(abs(decision.position - decision.soloist) < 0.3, "${decision.position} against ${decision.soloist}")
        assertTrue(abs(state.playhead - decision.position) < 0.4, "${state.playhead} against ${decision.position}")
        state.stop()
    }
}
