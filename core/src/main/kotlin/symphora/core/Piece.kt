package symphora.core

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

const val START = "start"
const val END = "end"

/** Smallest distance in seconds between two marks of one track. */
const val MIN_GAP = 0.005

/**
 * A moment in the music, shared by all tracks of a piece. [measure] is the musical position
 * (42.5 is halfway through measure 42) and may be left open. Two consecutive marks with the same
 * measure describe a standstill, such as a fermata.
 */
@Serializable
data class Mark(val id: String, val measure: Double? = null)

/** One performance. [times] holds the second at which each mark is heard, for the marks placed so far. */
@Serializable
data class Track(
    val id: String,
    val name: String,
    /** Path relative to the Symphora folder, with forward slashes. */
    val audio: String,
    val times: Map<String, Double> = emptyMap(),
    /** Whether the annotator has declared this track finished. */
    val done: Boolean = false,
)

/** A mark as shown in a track: [placed] by a human, or else only expected at [time]. */
data class ShownMark(val mark: Mark, val time: Double, val placed: Boolean)

/** A music piece with its [marks] in musical order. In every track, placed times follow that order. */
@Serializable
data class Piece(
    val name: String,
    val marks: List<Mark> = emptyList(),
    val tracks: List<Track> = emptyList(),
    /** Id of the track that the others are aligned to. A reminder for the annotator; nothing depends on it. */
    val reference: String? = null,
) {
    init {
        require(marks.map { it.id }.toSet().size == marks.size) { "Duplicate mark ids" }
        require(tracks.map { it.id }.toSet().size == tracks.size) { "Duplicate track ids" }
        require(reference == null || tracks.any { it.id == reference }) { "The reference is not a track of this piece" }
        for (track in tracks) {
            require(marks.map { it.id }.containsAll(track.times.keys)) { "${track.name} has a time for an unknown mark" }
            val times = marks.mapNotNull { track.times[it.id] }
            require(times.zipWithNext().all { (a, b) -> a < b }) { "The marks of ${track.name} are out of order" }
        }
        val measures = marks.mapNotNull { it.measure }
        require(measures.zipWithNext().all { (a, b) -> a <= b }) { "Measures must not go backwards" }
    }

    fun track(id: String): Track = tracks.first { it.id == id }

    /** Converts time in track [from] to time in track [to], using the marks placed in both. */
    fun mapBetween(from: String, to: String): TimeMap {
        val a = track(from).times
        val b = track(to).times
        return TimeMap(marks.mapNotNull { mark -> a[mark.id]?.let { x -> b[mark.id]?.let { y -> x to y } } })
    }

    /** All marks as seen in [trackId]. Unplaced ones are estimated from [preferred], or another track that has them. */
    fun shownMarks(trackId: String, preferred: String? = null): List<ShownMark> {
        val own = track(trackId).times
        val others = tracks.filter { it.id != trackId }.sortedBy { it.id != preferred }
        var previous = Double.NEGATIVE_INFINITY
        return marks.mapIndexedNotNull { index, mark ->
            val placed = own[mark.id]
            val time = placed ?: others.firstOrNull { mark.id in it.times }?.let { other ->
                val next = marks.drop(index + 1).firstNotNullOfOrNull { own[it.id] } ?: Double.POSITIVE_INFINITY
                mapBetween(other.id, trackId)(other.times.getValue(mark.id)).coerceAtLeast(previous).coerceAtMost(next)
            }
            time?.let {
                previous = it
                ShownMark(mark, it, placed != null)
            }
        }
    }

    /** The range in which [markId] can be placed in [trackId] without passing another placed mark. */
    private fun room(trackId: String, markId: String): ClosedRange<Double> {
        val times = track(trackId).times
        val index = marks.indexOfFirst { it.id == markId }
        val previous = marks.take(index).mapNotNull { times[it.id] }.lastOrNull()
        val next = marks.drop(index + 1).firstNotNullOfOrNull { times[it.id] }
        return (previous?.plus(MIN_GAP) ?: 0.0)..(next?.minus(MIN_GAP) ?: Double.MAX_VALUE)
    }

    /** Places or moves a mark, stopping at its neighbours. */
    fun moveMark(trackId: String, markId: String, time: Double): Piece {
        val room = room(trackId, markId)
        if (room.isEmpty()) return this
        return withTrack(trackId) { it.copy(times = it.times + (markId to time.coerceIn(room))) }
    }

    /** Places the first or last mark of the piece, or returns null when other marks are in the way. */
    fun placeBoundary(trackId: String, markId: String, time: Double): Piece? {
        require(markId == START || markId == END)
        val extended = when {
            marks.any { it.id == markId } -> this
            markId == START -> copy(marks = listOf(Mark(START)) + marks)
            else -> copy(marks = marks + Mark(END))
        }
        return if (time in extended.room(trackId, markId)) extended.moveMark(trackId, markId, time) else null
    }

    /**
     * Adds a mark at [time] in [trackId]. It is also placed at the corresponding moment in [partner]
     * when that lies between marks both tracks have; elsewhere the estimate would be too rough.
     * Returns the new piece and the mark's id, or null when the moment is outside start and end or
     * too close to another mark.
     */
    fun addMark(trackId: String, time: Double, partner: String? = null): Pair<Piece, String>? {
        val index = shownMarks(trackId, partner).filter { it.time <= time }
            .maxOfOrNull { shown -> marks.indexOf(shown.mark) + 1 } ?: 0
        if (index == 0 && marks.firstOrNull()?.id == START) return null
        if (index == marks.size && marks.lastOrNull()?.id == END) return null
        val id = "m" + ((marks.mapNotNull { it.id.removePrefix("m").toIntOrNull() }.maxOrNull() ?: 0) + 1)
        val extended = copy(marks = marks.take(index) + Mark(id) + marks.drop(index))
        if (time !in extended.room(trackId, id)) return null
        var result = extended.moveMark(trackId, id, time)
        if (partner != null && isBetweenShared(trackId, partner, time)) {
            result = result.moveMark(partner, id, mapBetween(trackId, partner)(time))
        }
        return result to id
    }

    private fun isBetweenShared(a: String, b: String, time: Double): Boolean {
        val shared = track(a).times.filterKeys { it in track(b).times }.values
        return shared.any { it < time } && shared.any { it > time }
    }

    /** Places marks at new times in one track, wherever they were; its other marks stay, and stop the new ones. */
    fun placeMarks(trackId: String, times: Map<String, Double>): Piece {
        val cleared = withTrack(trackId) { it.copy(times = it.times - times.keys) }
        return marks.filter { it.id in times }.fold(cleared) { piece, mark ->
            piece.moveMark(trackId, mark.id, times.getValue(mark.id))
        }
    }

    /** Takes marks out of one track, to be placed again. A mark that no track has any more disappears. */
    fun unplace(trackId: String, markIds: Set<String>): Piece {
        val changed = withTrack(trackId) { it.copy(times = it.times - markIds) }
        return changed.copy(marks = marks.filter { mark -> mark.id !in markIds || changed.tracks.any { mark.id in it.times } })
    }

    /** Removes a mark from the piece, and so from every track. */
    fun removeMark(markId: String): Piece = copy(
        marks = marks.filter { it.id != markId },
        tracks = tracks.map { it.copy(times = it.times - markId) },
    )

    /** Sets the musical position of a mark, or returns null when it would go backwards. */
    fun setMeasure(markId: String, measure: Double?): Piece? {
        val changed = marks.map { if (it.id == markId) it.copy(measure = measure) else it }
        val measures = changed.mapNotNull { it.measure }
        return if (measures.zipWithNext().all { (a, b) -> a <= b }) copy(marks = changed) else null
    }

    fun addTrack(track: Track): Piece = copy(tracks = tracks + track)

    fun removeTrack(trackId: String): Piece = copy(
        tracks = tracks.filter { it.id != trackId },
        reference = reference.takeIf { it != trackId },
    )

    fun setDone(trackId: String, done: Boolean): Piece = withTrack(trackId) { it.copy(done = done) }

    private fun withTrack(id: String, change: (Track) -> Track) =
        copy(tracks = tracks.map { if (it.id == id) change(it) else it })

    fun toJson(): String = json.encodeToString(serializer(), this) + "\n"

    companion object {
        private val json = Json { prettyPrint = true }

        fun fromJson(text: String): Piece = json.decodeFromString(serializer(), text)
    }
}
