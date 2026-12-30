package symphora.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PieceTest {
    private val empty = Piece("Test").addTrack(Track("a", "A", "a.wav")).addTrack(Track("b", "B", "b.wav"))
    private val bounded = empty
        .placeBoundary("a", START, 1.0)!!.placeBoundary("a", END, 11.0)!!
        .placeBoundary("b", START, 2.0)!!.placeBoundary("b", END, 22.0)!!

    /** Adds a mark in b that the reference a hears at [time]. */
    private fun Piece.addToBoth(time: Double) = addMark("b", mapBetween("a", "b")(time))

    @Test
    fun `time map is linear between points and runs at equal speed outside`() {
        val map = bounded.mapBetween("a", "b")
        assertEquals(12.0, map(6.0), 1e-9)
        assertEquals(1.5, map(0.5), 1e-9)
        assertEquals(23.0, map(12.0), 1e-9)
        for (t in listOf(0.0, 1.0, 3.3, 11.0, 15.0)) assertEquals(t, map.inverse()(map(t)), 1e-9)
        assertEquals(5.0, empty.mapBetween("a", "b")(5.0))
    }

    @Test
    fun `adding a mark places it in both tracks without changing the alignment`() {
        val (piece, id) = bounded.addToBoth(6.0)!!
        assertEquals(listOf(START, id, END), piece.marks.map { it.id })
        assertEquals(12.0, piece.track("b").times.getValue(id), 1e-9)
        val adjusted = piece.moveMark("b", id, 10.0)
        assertEquals(6.0, adjusted.mapBetween("a", "b")(3.5), 1e-9)
    }

    @Test
    fun `a new mark is only suggested in the reference without shared marks around it`() {
        val (piece, id) = empty.addToBoth(6.0)!!
        assertTrue(id !in piece.track("a").times)
        assertEquals(false, piece.shownMarks("a").single().placed)
    }

    @Test
    fun `marks missing in a track are shown where they are expected`() {
        val (piece, id) = bounded.addMark("a", 6.0)!!
        val shown = piece.shownMarks("b").single { it.mark.id == id }
        assertEquals(false, shown.placed)
        assertEquals(12.0, shown.time, 1e-9)
    }

    @Test
    fun `new marks are ordered around marks this track does not have yet`() {
        val (one, first) = bounded.addMark("a", 6.0)!!
        val (two, second) = one.addMark("b", 14.0)!!
        assertEquals(listOf(START, first, second, END), two.marks.map { it.id })
    }

    @Test
    fun `a moved mark stops at its neighbours`() {
        val (piece, id) = bounded.addToBoth(6.0)!!
        assertEquals(11.0 - MIN_GAP, piece.moveMark("a", id, 99.0).track("a").times.getValue(id), 1e-9)
        assertEquals(1.0 + MIN_GAP, piece.moveMark("a", id, -5.0).track("a").times.getValue(id), 1e-9)
    }

    @Test
    fun `impossible places are refused`() {
        assertNull(bounded.addMark("a", 0.5))
        assertNull(bounded.addMark("a", 12.0))
        assertNull(bounded.addMark("a", 1.001))
        assertNull(bounded.placeBoundary("a", START, 12.0))
        assertNotNull(bounded.placeBoundary("a", START, 3.0))
    }

    @Test
    fun `measures never go backwards but may stand still`() {
        val (piece, id) = bounded.addToBoth(6.0)!!
        val numbered = piece.setMeasure(START, 1.0)!!.setMeasure(id, 4.0)!!
        assertNull(numbered.setMeasure(END, 3.0))
        assertNotNull(numbered.setMeasure(END, 4.0))
    }

    @Test
    fun `unplacing keeps a mark for the tracks that still have it`() {
        val (piece, id) = bounded.addToBoth(6.0)!!
        val redo = piece.moveMark("b", id, 9.0).unplace("b", setOf(id))
        assertEquals(6.0, redo.track("a").times[id])
        val shown = redo.shownMarks("b").single { it.mark.id == id }
        assertEquals(false, shown.placed)
        assertEquals(12.0, shown.time, 1e-9)
        assertEquals(listOf(START, END), redo.unplace("a", setOf(id)).marks.map { it.id })
    }

    @Test
    fun `placing several marks keeps the others and the order`() {
        val (one, first) = bounded.addToBoth(4.0)!!
        val (two, second) = one.addToBoth(6.0)!!
        val (three, third) = two.addToBoth(8.0)!!
        val placed = three.placeMarks("b", mapOf(first to 15.0, second to 15.5))
        assertEquals(15.0, placed.track("b").times[first])
        assertEquals(15.5, placed.track("b").times[second])
        assertEquals(16.0, placed.track("b").times.getValue(third), 1e-9)
        assertEquals(three.track("a"), placed.track("a"))
        val pushed = three.placeMarks("b", mapOf(second to 99.0))
        assertEquals(16.0 - MIN_GAP, pushed.track("b").times.getValue(second), 1e-9)
    }

    @Test
    fun `doubt disappears when a mark is moved, trusted or taken out`() {
        val (one, first) = bounded.addToBoth(4.0)!!
        val (two, second) = one.addToBoth(6.0)!!
        val (three, third) = two.addToBoth(8.0)!!
        val ids = setOf(first, second, third)
        val doubtful = three.placeMarks("b", ids.associateWith { three.track("b").times.getValue(it) + 0.1 }, ids)
        assertEquals(ids, Piece.fromJson(doubtful.toJson()).track("b").doubtful)
        val checked = doubtful.moveMark("b", first, 9.0).trust("b", setOf(second)).unplace("b", setOf(third))
        assertTrue(checked.track("b").doubtful.isEmpty())
        assertEquals(setOf(second, third), doubtful.removeMark(first).track("b").doubtful)
    }

    @Test
    fun `replacing marks keeps start and end and allows tracks to miss some`() {
        val old = bounded.addToBoth(6.0)!!.first.addTrack(Track("c", "C", "c.wav"))
        val part = Part(8.0, 12.0)
        val piece = old.replaceMarks(2, mapOf("a" to listOf(3.0, 5.0), "b" to listOf(6.5, null)), mapOf("b" to listOf(part)))
        assertEquals(listOf(START, "m1", "m2", END), piece.marks.map { it.id })
        assertEquals(mapOf(START to 1.0, END to 11.0, "m1" to 3.0, "m2" to 5.0), piece.track("a").times)
        assertEquals(setOf(START, END, "m1"), piece.track("b").times.keys)
        assertTrue(piece.track("c").times.isEmpty())
        assertEquals(piece, Piece.fromJson(piece.toJson()))
        assertTrue(piece.settle("b", part).track("b").unmatched.isEmpty())
    }

    @Test
    fun `there is always a reference`() {
        assertEquals("a", empty.reference)
        assertEquals("b", empty.removeTrack("a").reference)
        assertEquals("a", empty.removeTrack("b").reference)
        assertNull(empty.removeTrack("a").removeTrack("b").reference)
        val old = empty.toJson().replace(Regex(",\\s*\"reference\": \"a\""), "")
        assertTrue("reference" !in old)
        assertEquals("a", Piece.fromJson(old).reference)
    }

    @Test
    fun `a mark in the reference is not placed in other tracks`() {
        val (piece, id) = bounded.addMark("a", 6.0)!!
        assertTrue(id !in piece.track("b").times)
    }

    @Test
    fun `removing a mark removes its times`() {
        val piece = bounded.removeMark(END)
        assertTrue(piece.tracks.none { END in it.times })
    }

    @Test
    fun `survives saving and loading and rejects damaged order`() {
        val (piece, id) = bounded.addToBoth(6.0)!!
        val json = piece.setMeasure(id, 42.5)!!.toJson()
        assertEquals(piece.setMeasure(id, 42.5), Piece.fromJson(json))
        assertFailsWith<IllegalArgumentException> { Piece.fromJson(json.replace("11.0", "0.1")) }
    }
}
