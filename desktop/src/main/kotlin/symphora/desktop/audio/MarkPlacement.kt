package symphora.desktop.audio

import kotlin.math.abs
import symphora.core.TimeMap

/** Estimates that differ by more than this many seconds are not trusted. */
const val MAX_DOUBT = 0.06

/** Shorter unmatched parts are left to interpolation. */
private const val SHORTEST_GAP = 1.0

/** Unmatched parts closer together than this are shown as one. */
private const val JOIN_GAPS = 0.5

/**
 * Marks at [times] in the reference. For every other track, [others] has the time of each mark, or
 * null where it could not be matched, and [gaps] the parts of that track without reliable matches.
 */
class Placement(val times: List<Double>, val others: List<List<Double?>>, val gaps: List<List<ClosedRange<Double>>>)

/**
 * Puts marks on as few notes as possible, such that straight lines between the marks are nowhere
 * more than [tolerance] seconds away from the alignment. So free playing gets more marks.
 */
fun placeMarks(reference: Listened, others: List<Listened>, tolerance: Double): Placement {
    val notes = reference.noteStarts()
    return placeMarks(notes, reference.range, estimateAll(notes, reference, others), others.map { it.range }, tolerance)
}

/** [estimates] has a list for every other track, with an estimate for each of the [notes]. */
internal fun placeMarks(
    notes: List<Double>,
    range: ClosedRange<Double>,
    estimates: List<List<Estimate>>,
    ranges: List<ClosedRange<Double>>,
    tolerance: Double,
): Placement {
    val reliable = estimates.indices.map { track -> reliableNotes(estimates[track], ranges[track]) }

    fun map(track: Int, marks: Set<Int>): TimeMap {
        val inner = reliable[track].filter { it in marks }.map { notes[it] to estimates[track][it].time }
        val ends = ranges[track]
        return TimeMap(listOf(range.start to ends.start) + inner + (range.endInclusive to ends.endInclusive))
    }

    /** The note that is furthest off, and by how much. */
    fun worst(marks: Set<Int>): Pair<Int, Double>? = estimates.indices.mapNotNull { track ->
        val map = map(track, marks)
        reliable[track].map { it to abs(map(notes[it]) - estimates[track][it].time) }.maxByOrNull { it.second }
    }.maxByOrNull { it.second }

    val marks = sortedSetOf<Int>()
    while (true) {
        val (note, error) = worst(marks) ?: break
        if (error <= tolerance) break
        marks += note
    }
    // Later marks can make earlier ones unnecessary.
    for (note in marks.toList()) if (worst(marks - note)!!.second <= tolerance) marks -= note

    return Placement(
        marks.map { notes[it] },
        estimates.indices.map { track ->
            val usable = reliable[track].toSet()
            marks.map { if (it in usable) estimates[track][it].time else null }
        },
        estimates.indices.map { track -> gaps(estimates[track], reliable[track], ranges[track]) },
    )
}

/** Notes without doubt, that also follow each other in the track. */
private fun reliableNotes(estimates: List<Estimate>, range: ClosedRange<Double>): List<Int> {
    var previous = range.start
    return estimates.indices.filter { note ->
        val estimate = estimates[note]
        val usable = estimate.doubt <= MAX_DOUBT &&
            estimate.time > previous + 0.01 && estimate.time < range.endInclusive - 0.01
        if (usable) previous = estimate.time
        usable
    }
}

private fun gaps(estimates: List<Estimate>, reliable: List<Int>, range: ClosedRange<Double>): List<ClosedRange<Double>> {
    val borders = listOf(-1) + reliable + estimates.size
    fun time(note: Int) = when (note) {
        -1 -> range.start
        estimates.size -> range.endInclusive
        else -> estimates[note].time
    }
    val joined = mutableListOf<ClosedRange<Double>>()
    for ((before, after) in borders.zipWithNext()) {
        if (after == before + 1) continue
        val last = joined.lastOrNull()
        if (last != null && time(before) - last.endInclusive < JOIN_GAPS) {
            joined[joined.size - 1] = last.start..time(after)
        } else {
            joined += time(before)..time(after)
        }
    }
    return joined.filter { it.endInclusive - it.start >= SHORTEST_GAP }
}
