package symphora.desktop

import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.PointerButton
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerKeyboardModifiers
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
import kotlin.math.exp
import kotlin.math.sin
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import org.jetbrains.skia.Image
import symphora.core.END
import symphora.core.Part
import symphora.core.Piece
import symphora.core.START

/** Drives the real screen, without a window, with two artificial performances of the same notes. */
class AnnotatorTest {
    private val folder = Files.createTempDirectory("symphora").toFile()
    private val files = PieceFiles(folder)
    private val tasks = ConcurrentLinkedQueue<Runnable>()

    /** Runs on the thread of the test, whenever it draws a frame, like the UI thread of the app. */
    private val uiThread = object : CoroutineDispatcher() {
        override fun dispatch(context: CoroutineContext, block: Runnable) {
            tasks += block
        }
    }
    private val state = Annotator(files, CoroutineScope(uiThread))
    private val scene = ImageComposeScene(1400, 800) { AnnotatorScreen(state) {} }
    private var clock = 0L

    // The second performance starts later and slows down halfway.
    private val firstNotes = List(17) { 1.0 + it * 0.5 }
    private val secondNotes = List(17) { 2.0 + it * 0.5 + maxOf(0, it - 8) * 0.25 }

    @AfterTest
    fun cleanUp() {
        state.stop()
        scene.close()
        folder.deleteRecursively()
    }

    private fun performance(name: String, notes: List<Double>, seconds: Int): File {
        val bytes = ByteArray(seconds * 44100 * 2)
        for (i in 0 until seconds * 44100) {
            val time = i / 44100.0
            val note = notes.indexOfLast { it <= time }
            if (note < 0) continue
            val value = (14000 * exp(-5 * (time - notes[note])) * sin(2 * PI * (300 + 40 * note) * time)).toInt()
            bytes[2 * i] = value.toByte()
            bytes[2 * i + 1] = (value shr 8).toByte()
        }
        val format = AudioFormat(44100f, 16, 1, true, false)
        return File(folder, "$name.wav").also {
            AudioSystem.write(AudioInputStream(ByteArrayInputStream(bytes), format, seconds * 44100L), AudioFileFormat.Type.WAVE, it)
        }
    }

    private fun frame(): Image {
        while (true) (tasks.poll() ?: break).run()
        return scene.render(clock.also { clock += 16_000_000 })
    }

    private fun waitFor(what: String, condition: () -> Boolean) {
        val deadline = System.nanoTime() + 20_000_000_000
        while (!condition()) {
            check(System.nanoTime() < deadline) { "Timed out waiting for $what: ${state.message}" }
            Thread.sleep(10)
            frame()
        }
        frame()
    }

    private fun pointer(type: PointerEventType, x: Double, y: Double, time: Long, button: PointerButton? = null, keys: PointerKeyboardModifiers? = null) {
        scene.sendPointerEvent(type, Offset(x.toFloat(), y.toFloat()), timeMillis = time, button = button, keyboardModifiers = keys)
        frame()
    }

    private var pointerTime = 1000L

    private fun press(x: Double, y: Double) = pointer(PointerEventType.Press, x, y, pointerTime, PointerButton.Primary)

    private fun release(x: Double, y: Double) = pointer(PointerEventType.Release, x, y, pointerTime + 40, PointerButton.Primary)

    private fun click(x: Double, y: Double, pause: Long = 1000) {
        pointerTime += pause
        pointer(PointerEventType.Move, x, y, pointerTime)
        press(x, y)
        release(x, y)
    }

    private fun click(x: Double, y: Double, keys: PointerKeyboardModifiers) {
        pointerTime += 1000
        pointer(PointerEventType.Press, x, y, pointerTime, PointerButton.Primary, keys)
        pointer(PointerEventType.Release, x, y, pointerTime + 40, PointerButton.Primary, keys)
    }

    private fun dragMark(from: Double, to: Double, y: Double) {
        pointerTime += 1000
        pointer(PointerEventType.Move, from, y, pointerTime)
        press(from, y)
        for (step in 1..5) pointer(PointerEventType.Move, from + (to - from) * step / 5, y, pointerTime + step)
        release(to, y)
    }

    /** Screen position of a moment on the time axis; the sidebar is 230 wide. */
    private fun x(time: Double) = 230 + (time - state.viewStart) * state.pixelsPerSecond

    private fun shoot(name: String) {
        val target = File("build/screenshots/$name.png")
        target.parentFile.mkdirs()
        target.writeBytes(frame().encodeToData()!!.bytes)
    }

    private fun time(track: String, mark: String) = state.piece!!.track(track).times[mark]

    private fun openTwoTracks() {
        frame()
        state.createPiece("Étude No. 1")
        assertEquals("etude-no-1", state.pieceId)
        state.importTracks(listOf(performance("One", firstNotes, 11), performance("Two", secondNotes, 14), File("notes.txt")))
        waitFor("import") { state.busy == null && state.clips.size == 2 }
        assertTrue("notes.txt" in state.message!!)
        assertEquals(listOf("one", "two"), state.lanes)
        assertEquals("one", state.active)
    }

    private fun markBoundaries() {
        for ((track, notes) in listOf("one" to firstNotes, "two" to secondNotes)) {
            state.activate(track)
            state.seek(state.toAxis(track, notes.first()))
            state.markStart()
            state.seek(state.toAxis(track, notes.last()))
            state.markEnd()
        }
    }

    @Test
    fun `start and end line up two tracks`() {
        openTwoTracks()
        markBoundaries()
        shoot("boundaries")
        assertEquals(secondNotes.first(), time("two", START)!!, 1e-6)
        assertEquals(secondNotes.last(), time("two", END)!!, 1e-6)
        assertEquals(secondNotes.last(), state.toTrack("two", firstNotes.last()), 1e-6)
    }

    @Test
    fun `double-click adds a mark and dragging it aligns the track`() {
        openTwoTracks()
        markBoundaries()
        val y = 650.0
        val spot = x(firstNotes[8])
        click(spot, y)
        click(spot, y, pause = 200)
        val id = state.selectedMark!!
        assertEquals(3, state.piece!!.marks.size)
        assertEquals(firstNotes[8], time("one", id)!!, 0.01)

        val target = x(state.toAxis("two", secondNotes[8]))
        dragMark(spot, target, y)
        shoot("aligned")
        assertEquals(secondNotes[8], time("two", id)!!, 0.02)
        for (i in firstNotes.indices) assertEquals(secondNotes[i], state.toTrack("two", firstNotes[i]), 0.02, "note $i")
        assertNull(state.drag)

        assertEquals(state.piece, Piece.fromJson(File(folder, "annotations/etude-no-1.json").readText()))
        state.undo()
        assertEquals(6.875, time("two", id)!! - 0.125, 0.3)
        state.undo()
        assertEquals(2, state.piece!!.marks.size)
        state.redo()
        state.redo()
        assertEquals(secondNotes[8], time("two", id)!!, 0.02)
    }

    @Test
    fun `dragging a dashed mark places it and dragging elsewhere loops`() {
        openTwoTracks()
        state.activate("one")
        state.seek(1.0)
        state.markStart()
        frame()
        assertNull(time("two", START))
        dragMark(x(1.0), x(2.0), 650.0)
        assertEquals(2.0, time("two", START)!!, 0.02)

        dragMark(x(4.0), x(6.0), 300.0)
        val loop = assertNotNull(state.loop)
        assertEquals(4.0, loop.start, 0.02)
        assertEquals(6.0, loop.endInclusive, 0.02)
        click(x(8.0), 300.0)
        assertNull(state.loop)
        assertEquals(8.0, state.playhead, 0.02)
    }

    @Test
    fun `another track can become the reference, and tracks can be removed and brought back`() {
        openTwoTracks()
        markBoundaries()
        val times = state.piece!!.tracks
        state.seek(firstNotes.last())
        state.makeReference("two")
        assertEquals(listOf("two", "one"), state.lanes)
        assertEquals(secondNotes.last(), state.playhead, 1e-6)
        assertEquals(firstNotes.last(), state.toTrack("one", secondNotes.last()), 1e-6)
        assertEquals(times, state.piece!!.tracks)
        frame()
        state.removeTrack("two")
        assertEquals(listOf("one"), state.lanes)
        assertEquals("one", state.active)
        frame()
        state.undo()
        assertEquals(listOf("two", "one"), state.lanes)
        waitFor("clip") { state.clips.size == 2 }
        state.undo()
        assertEquals("one", state.reference)
    }

    @Test
    fun `other tracks can be shown and hidden, and one track is always active`() {
        openTwoTracks()
        val more = (3..6).map { n -> performance("Track $n", List(17) { 0.2 * n + it * (0.4 + 0.02 * n) }, 11) }
        state.importTracks(more)
        waitFor("import") { state.busy == null && state.clips.size == 5 }
        assertEquals(listOf("one", "two", "track-3", "track-4", "track-5"), state.lanes)
        for (id in state.lanes) {
            state.activate(id)
            state.seek(state.toAxis(id, 1.0))
            state.markStart()
        }
        shoot("five lanes")

        state.activate("track-6")
        waitFor("sixth clip") { state.clips.size == 6 }
        repeat(60) { frame() }
        shoot("six lanes")
        state.toggleVisible("track-6")
        assertEquals("one", state.active)
        assertFalse("track-6" in state.clips)
        state.toggleVisible("one")
        assertTrue("one" in state.lanes)

        state.activateNeighbour(-1)
        assertEquals("one", state.active)
        state.activateNeighbour(1)
        assertEquals("two", state.active)
        // A click on the second of five lanes, then on the title of the third.
        for (id in listOf("track-4", "track-5")) state.toggleVisible(id)
        frame()
        click(x(5.0), 200.0)
        assertEquals("one", state.active)
        val moment = state.playhead
        click(x(5.0), 547.0)
        assertEquals("track-3", state.active)
        assertEquals(moment, state.playhead, 0.02)
    }

    @Test
    fun `a mark added in the reference stays there, others get it when it is placed`() {
        openTwoTracks()
        markBoundaries()
        val id = state.addMark("one", 4.0).let { state.selectedMark!! }
        assertNull(time("two", id))
        state.addMark("two", 6.0)
        assertEquals(6.0, time("one", state.selectedMark!!)!!, 1e-6)
    }

    @Test
    fun `another piece does not reuse audio of a track with the same name`() {
        openTwoTracks()
        val old = state.clips.getValue("one")
        state.createPiece("Other")
        assertTrue(state.clips.isEmpty())
        state.importTracks(listOf(performance("One", secondNotes, 14)))
        waitFor("import") { state.busy == null && "one" in state.clips }
        assertTrue(state.clips.getValue("one") !== old)
        assertEquals(14.0, state.clips.getValue("one").duration, 1e-6)
    }

    @Test
    fun `done is shown, saved and undone`() {
        openTwoTracks()
        state.toggleDone("one")
        state.toggleDone("two")
        shoot("status")
        val saved = files.load("etude-no-1")
        assertEquals("one", saved.reference)
        assertTrue(saved.tracks.all { it.done })
        state.toggleDone("one")
        assertFalse(state.piece!!.track("one").done)
    }

    @Test
    fun `any mark can be deleted by clicking its label, and several at once`() {
        openTwoTracks()
        markBoundaries()
        for (time in 2..7) state.addMark("two", time.toDouble())
        frame()
        fun ids() = state.piece!!.marks.map { it.id }
        val labels = 130.0
        click(x(3.0) + 14, labels)
        assertEquals("m2", state.selectedMark)
        state.removeSelected()
        assertEquals(listOf(START, "m1", "m3", "m4", "m5", "m6", END), ids())

        click(x(2.0), 300.0)
        click(x(4.0), 300.0, PointerKeyboardModifiers(isCtrlPressed = true))
        assertEquals(setOf("m1", "m3"), state.selectedMarks)
        click(x(6.0), 300.0, PointerKeyboardModifiers(isShiftPressed = true))
        click(x(4.0), 300.0, PointerKeyboardModifiers(isCtrlPressed = true))
        click(x(6.5), 300.0, PointerKeyboardModifiers(isCtrlPressed = true))
        assertEquals(setOf("m1", "m4", "m5"), state.selectedMarks)
        shoot("selection")
        state.removeSelected()
        assertEquals(listOf(START, "m3", "m6", END), ids())
        assertTrue(state.selectedMarks.isEmpty())
        state.undo()
        assertEquals(7, ids().size)

        click(x(7.0), 300.0)
        click(x(7.5), 300.0)
        assertTrue(state.selectedMarks.isEmpty())
    }

    @Test
    fun `a segment of one track can be cleared and placed again`() {
        openTwoTracks()
        markBoundaries()
        for (time in 2..7) state.addMark("two", time.toDouble())
        frame()
        val before = state.piece!!
        dragMark(x(2.5), x(5.5), 650.0)
        assertEquals(setOf("m2", "m3", "m4"), state.selectedMarks)
        assertEquals("two", state.active)
        state.unplaceSelected()
        shoot("cleared")
        assertEquals(before.track("one"), state.piece!!.track("one"))
        assertEquals(before.marks, state.piece!!.marks)
        assertEquals(setOf(START, "m1", "m5", "m6", END), state.piece!!.track("two").times.keys)
        state.seek(3.1)
        state.placeNext()
        assertNotNull(time("two", "m2"))
        assertNull(time("two", "m3"))
        state.undo()
        state.undo()
        assertEquals(before, state.piece)
    }

    @Test
    fun `marks of the active track are estimated from the reference, for everything or a part`() {
        openTwoTracks()
        state.estimateAll()
        assertTrue("another track" in state.message!!)
        state.activate("two")
        state.estimateAll()
        assertTrue("start and end" in state.message!!)
        markBoundaries()
        val notes = listOf(2, 5, 8, 9, 12, 14)
        for (note in notes) state.addMark("two", firstNotes[note] + 0.05)
        val before = state.piece!!
        fun error(index: Int) = kotlin.math.abs(time("two", "m${index + 1}")!! - secondNotes[notes[index]] - 0.05)
        assertTrue(notes.indices.any { error(it) > 0.3 })

        dragMark(x(firstNotes[7]), x(firstNotes[10]), 650.0)
        state.estimateSegment()
        waitFor("estimate") { state.busy == null }
        assertEquals(setOf("m3", "m4"), before.marks.map { it.id }.filter { time("two", it) != before.track("two").times[it] }.toSet())

        state.estimateAll()
        waitFor("estimate") { state.busy == null }
        for (index in notes.indices) assertTrue(error(index) < 0.06, "mark $index is ${error(index)} off")
        assertEquals(before.track("one"), state.piece!!.track("one"))
        assertEquals(before.track("two").times[END], time("two", END))
        assertTrue(state.piece!!.track("two").doubtful.isEmpty(), "${state.piece!!.track("two").doubtful}")
        shoot("estimated")
        state.undo()
        state.undo()
        assertEquals(before, state.piece)
        state.showHelp = true
        shoot("help")
    }

    @Test
    fun `other tracks help to estimate, and doubtful marks are checked one by one`() {
        openTwoTracks()
        markBoundaries()
        val thirdNotes = List(17) { 0.5 + it * 0.6 }
        state.importTracks(listOf(performance("Three", thirdNotes, 12)))
        waitFor("import") { state.busy == null }
        waitFor("clip") { "three" in state.clips }
        state.activate("three")
        state.seek(state.toAxis("three", thirdNotes.first()))
        state.markStart()
        state.seek(state.toAxis("three", thirdNotes.last()))
        state.markEnd()
        for (note in listOf(4, 8, 12)) state.addMark("one", firstNotes[note])
        state.activate("two")
        state.estimateAll()
        assertTrue("checking: 1" in state.busy!!)
        waitFor("estimate") { state.busy == null }
        assertEquals(secondNotes[8], time("two", "m2")!!, 0.05)

        val piece = state.piece!!
        files.save("doubts", piece.placeMarks("two", mapOf("m1" to secondNotes[4], "m3" to secondNotes[12]), setOf("m1", "m3")))
        state.openPiece("doubts")
        waitFor("clips") { state.clips.size == 3 }
        shoot("doubt")
        state.checkNext()
        assertEquals("two" to "m1", state.active to state.selectedMark)
        state.stop()
        state.acceptSelected()
        state.checkNext()
        assertEquals("m3", state.selectedMark)
        state.stop()
        state.nudgeSelected(0.01)
        assertTrue(state.piece!!.track("two").doubtful.isEmpty())
    }

    @Test
    fun `marks are placed in all tracks at once and unmatched parts can be settled`() {
        openTwoTracks()
        markBoundaries()
        state.addMark("one", 3.3)
        val before = state.piece!!
        state.placeAutomatically(0.05)
        waitFor("placement") { state.busy == null }
        assertTrue(state.piece!!.marks.size in 3..8, "${state.piece!!.marks}")
        for (i in firstNotes.indices) assertEquals(secondNotes[i], state.toTrack("two", firstNotes[i]), 0.1, "note $i")
        state.undo()
        assertEquals(before.tracks, state.piece!!.tracks)

        val parts = listOf(Part(3.0, 4.5), Part(8.0, 9.5))
        files.save("gaps", before.replaceMarks(2, mapOf("one" to listOf(2.5, 6.0), "two" to listOf(null, 8.0)), mapOf("two" to parts)))
        state.openPiece("gaps")
        waitFor("clips") { state.clips.size == 2 }
        shoot("unmatched")
        state.checkNext()
        assertEquals("two", state.active)
        state.checkNext()
        assertTrue(state.toAxis("two", 8.0) in state.loop!!)
        state.stop()
        state.acceptSelected()
        assertEquals(listOf(parts[0]), state.piece!!.track("two").unmatched)
    }

    @Test
    fun `typing suspends the shortcuts until the waveform is clicked`() {
        openTwoTracks()
        val field = 10 + 20 + 6 + 28 + 6 + 10.0
        click(100.0, field)
        assertTrue(state.isTyping)
        click(x(3.0), 300.0)
        assertFalse(state.isTyping)
    }
}
