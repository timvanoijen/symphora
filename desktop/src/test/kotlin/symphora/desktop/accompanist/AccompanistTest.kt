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
import symphora.desktop.audio.Output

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
        val x = 16 + 190 + 0.5f * (1400 - 190 - 32)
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
    fun `each part has its own volume and dragging it does not move the starting point`() {
        openConcert()
        shoot("accompanist-volumes")
        fun send(type: PointerEventType, x: Float, button: PointerButton? = null) {
            scene.sendPointerEvent(type, Offset(x, SLIDER_Y), timeMillis = clock / 1_000_000, button = button)
            frame()
        }
        send(PointerEventType.Move, SLIDER_MIDDLE + 15)
        send(PointerEventType.Press, SLIDER_MIDDLE + 15, PointerButton.Primary)
        assertTrue(state.volumeOf(Part.ORCHESTRA) in 0.6f..0.8f, "${state.volumeOf(Part.ORCHESTRA)}")
        send(PointerEventType.Move, SLIDER_MIDDLE)
        assertEquals(0.5f, state.volumeOf(Part.ORCHESTRA), 0.05f)
        // Beyond the end is silence, not less.
        send(PointerEventType.Move, SLIDER_MIDDLE - 200)
        send(PointerEventType.Release, SLIDER_MIDDLE - 200, PointerButton.Primary)
        for (i in 0 until 60) frame()
        assertEquals(0f, state.volumeOf(Part.ORCHESTRA))
        assertEquals(1f, state.volumeOf(Part.PIANO))
        assertEquals(0.0, state.start)
    }

    private fun click(x: Float, y: Float) {
        for (type in listOf(PointerEventType.Move, PointerEventType.Press, PointerEventType.Release)) {
            scene.sendPointerEvent(type, Offset(x, y), timeMillis = clock / 1_000_000, button = if (type == PointerEventType.Move) null else PointerButton.Primary)
            frame()
        }
        frame()
    }

    @Test
    fun `parts are turned on and off separately`() {
        openConcert()
        click(39f, SLIDER_Y)
        assertEquals(Hearing.PIANO, state.hearing)
        state.toggleHeard(Part.PIANO)
        assertEquals(Hearing.SOLOIST, state.hearing)
        click(39f, SLIDER_Y)
        assertEquals(Hearing.ORCHESTRA, state.hearing)
        state.toggleHeard(Part.PIANO)
        assertEquals(Hearing.BOTH, state.hearing)
        state.toggleHeard(Part.SOLOIST)
        assertTrue(!state.hearSoloist)
    }

    @Test
    fun `pieces are in a menu and settings in a panel`() {
        openConcert()
        state.close()
        frame()
        val second = files.mix("mozart-concerto-12-a").also { it.parentFile.mkdirs() }
        second.createNewFile()
        val fresh = Accompanist(files, CoroutineScope(uiThread), Python(repository))
        val other = ImageComposeScene(1400, 800) { AccompanistScreen(fresh, {}, {}) }
        try {
            fun press(x: Float, y: Float) {
                for (type in listOf(PointerEventType.Move, PointerEventType.Press, PointerEventType.Release)) {
                    other.sendPointerEvent(type, Offset(x, y), timeMillis = clock / 1_000_000, button = if (type == PointerEventType.Move) null else PointerButton.Primary)
                    repeat(2) { other.render(clock.also { clock += 16_000_000 }) }
                }
            }
            fun shootOther(name: String) {
                frame()
                File("build/screenshots/$name.png").writeBytes(assertNotNull(other.render(clock.also { clock += 16_000_000 }).encodeToData()).bytes)
            }
            waitFor("the devices") { fresh.outputs.size > 1 || fresh.inputs.isNotEmpty() }
            shootOther("accompanist-empty")
            press(60f, 26f)
            shootOther("accompanist-menu")
            // The second in the list, below the title.
            press(100f, 105f)
            assertEquals("small", fresh.concert)
            waitFor("the recording") { fresh.orchestra != null }
            press(1369f, 26f)
            shootOther("accompanist-automatic")
            fresh.changeAutomatic(false)
            repeat(2) { other.render(clock.also { clock += 16_000_000 }) }
            shootOther("accompanist-settings")
            // Near the right end of the first slider.
            val before = fresh.threshold
            press(1330f, 211f)
            assertTrue(fresh.threshold > before, "${fresh.threshold}")
        } finally {
            fresh.close()
            other.close()
        }
    }

    @Test
    fun `the chosen output is used again when it is connected`() {
        waitFor("the devices") { state.outputs.size > 1 || state.inputs.isNotEmpty() }
        assertEquals(Output.standard, state.output)
        assumeTrue(state.outputs.size > 1, "needs a sound card")
        val device = state.outputs.last()
        state.choose(device)
        openConcert()
        state.togglePlay()
        waitFor("playback") { state.playhead > 0.5 }
        state.togglePlay()
        assertEquals(null, state.message)

        val next = Accompanist(files, CoroutineScope(uiThread), Python(repository))
        waitFor("the same device") { next.output.name == device.name }
        assertEquals(null, next.missingOutput)
        ChosenDevices(files.devices).output = "A device that is not there"
        val last = Accompanist(files, CoroutineScope(uiThread), Python(repository))
        waitFor("the missing device") { last.missingOutput == "A device that is not there" }
        assertEquals(Output.standard, last.output)
    }

    @Test
    fun `each input keeps its own settings`() {
        val mixer = javax.sound.sampled.AudioSystem.getMixerInfo().firstOrNull()
        assumeTrue(mixer != null, "needs a sound card")
        val near = SoloInput.Device("near: 1=2", mixer!!)
        val far = SoloInput.Device("far", mixer)
        state.choose(near)
        assertTrue(state.automatic)
        state.changeAutomatic(false)
        state.changeThreshold(-66.0)
        state.changeDelay(90)
        state.choose(far)
        assertEquals(-50.0 to 60, state.threshold to state.delay)
        assertTrue(state.automatic)
        state.changeDelay(20)
        val next = Accompanist(files, CoroutineScope(uiThread), Python(repository))
        next.choose(near)
        assertEquals(-66.0 to 90, next.threshold to next.delay)
        assertTrue(!next.automatic)
        next.choose(far)
        assertEquals(-50.0 to 20, next.threshold to next.delay)
    }

    @Test
    fun `the orchestra leads until the soloist enters and then follows`() {
        assumeTrue(File(repository, "ml/.venv").exists() && File(repository, "data/models/current.txt").exists(), "needs the trained models")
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
        assertTrue(!state.reporting, "only when it is turned on")
        state.changeReporting(true)
        frame()
        shoot("accompanist-report")
        click(700f, 670f)
        waitFor("the report") { state.report != null }
        shoot("accompanist-reported")
        assertTrue(state.report!!.stored)
        assertTrue(state.isAccompanying, "the music goes on")
        val session = File(folder, "data/sessions").listFiles()!!.single()
        assertTrue("playhead" in File(session, "reports.jsonl").readText())
        assertTrue(Accompanist(files, CoroutineScope(uiThread), Python(repository)).reporting, "remembered")
        // The keyboard is only taken when the box is clicked.
        assertTrue(!state.isTyping)
        click(400f, 570f)
        assertTrue(state.isTyping)
        state.note = "It was \"late\""
        frame()
        shoot("accompanist-note")
        click(1320f, 570f)
        assertEquals(null, state.explaining)
        assertTrue(!state.isTyping)
        val notes = File(session, "notes.jsonl")
        assertEquals("""{"report":0,"note":"It was \"late\""}""", notes.readText().trim())
        // Without an explanation it goes away by itself.
        state.report()
        waitFor("the box") { state.explaining != null }
        waitFor("the box to close", 14) { state.explaining == null }
        assertEquals(1, notes.readLines().size)
        assertEquals(2, File(session, "reports.jsonl").readLines().size)
        state.stop()
    }

    private companion object {
        /** In the controls of the orchestra. */
        const val SLIDER_MIDDLE = 108f
        const val SLIDER_Y = 210f
    }
}
