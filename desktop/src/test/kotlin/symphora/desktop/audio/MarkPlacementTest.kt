package symphora.desktop.audio

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import symphora.core.TimeMap

class MarkPlacementTest {
    private val notes = List(99) { 1.0 + it }

    private fun place(tolerance: Double, vararg others: (Double) -> Estimate) =
        placeMarks(notes, 0.0..100.0, others.map { notes.map(it) }, others.map { 0.0..it(100.0).time }, tolerance)

    @Test
    fun `a steady tempo needs no marks and a change of tempo one`() {
        assertTrue(place(0.1, { Estimate(1.3 * it, 0.0) }).times.isEmpty())
        val slower = place(0.1, { Estimate(if (it < 40) it else 40 + 1.5 * (it - 40), 0.0) })
        assertEquals(listOf(40.0), slower.times)
        assertEquals(listOf<Double?>(40.0), slower.others[0])
    }

    @Test
    fun `interpolation stays within the tolerance in every track`() {
        val curves = listOf<(Double) -> Double>({ it + 0.004 * it * it }, { it + 2 * kotlin.math.sin(it / 9) })
        val tight = place(0.05, { Estimate(curves[0](it), 0.0) }, { Estimate(curves[1](it), 0.0) })
        val loose = place(0.2, { Estimate(curves[0](it), 0.0) }, { Estimate(curves[1](it), 0.0) })
        assertTrue(loose.times.size < tight.times.size && tight.times.size < 60, "${loose.times.size}, ${tight.times.size}")
        for ((track, curve) in curves.withIndex()) {
            val points = listOf(0.0 to 0.0) + tight.times.zip(tight.others[track].map { it!! }) + (100.0 to curve(100.0))
            val map = TimeMap(points)
            for (note in notes) assertTrue(abs(map(note) - curve(note)) <= 0.05 + 1e-9)
        }
    }

    @Test
    fun `a doubtful part gets a gap and no marks, only in the track concerned`() {
        val bend = { time: Double -> time + 0.01 * time * time }
        val placement = place(0.05, { Estimate(bend(it), 0.0) }, { Estimate(bend(it), if (it in 30.0..40.0) 1.0 else 0.0) })
        assertTrue(placement.gaps[0].isEmpty())
        val gap = placement.gaps[1].single()
        assertEquals(bend(29.0), gap.start, 1e-9)
        assertEquals(bend(41.0), gap.endInclusive, 1e-9)
        val inside = placement.times.indices.filter { placement.times[it] in 30.0..40.0 }
        assertTrue(inside.isNotEmpty())
        for (mark in inside) {
            assertNotNull(placement.others[0][mark])
            assertNull(placement.others[1][mark])
        }
    }
}
