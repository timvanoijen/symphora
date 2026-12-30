package symphora.desktop

import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import kotlin.math.abs
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import symphora.core.END
import symphora.core.Part
import symphora.core.Piece
import symphora.core.START
import symphora.core.ShownMark
import symphora.core.TimeMap
import symphora.core.Track
import symphora.desktop.audio.AUDIO_EXTENSIONS
import symphora.desktop.audio.Clip
import symphora.desktop.audio.Course
import symphora.desktop.audio.Listened
import symphora.desktop.audio.MAX_DOUBT
import symphora.desktop.audio.Player
import symphora.desktop.audio.Voice
import symphora.desktop.audio.estimate
import symphora.desktop.audio.convertToWav
import symphora.desktop.audio.loadMono
import symphora.desktop.audio.placeMarks

enum class Hear { UPPER, BOTH, LOWER }

/** A mark in one track, being moved to [time] (in that track) but not yet saved. */
data class Drag(val trackId: String, val markId: String, val time: Double)

/**
 * Everything the annotation screen shows and does.
 *
 * There is one time axis: that of the [upper] track. The [lower] track is stretched onto it, so
 * the playhead, the loop and the view are all in seconds of the upper track.
 */
class Annotator(private val files: PieceFiles, private val scope: CoroutineScope) {
    var pieces by mutableStateOf(files.list())
        private set
    var pieceId by mutableStateOf<String?>(null)
        private set
    var piece by mutableStateOf<Piece?>(null)
        private set
    var upper by mutableStateOf<String?>(null)
        private set
    var lower by mutableStateOf<String?>(null)
        private set

    /** The track that new marks go to. */
    var active by mutableStateOf<String?>(null)
    var selectedMarks by mutableStateOf(emptySet<String>())
        private set
    private var lastSelected: String? = null

    /** The selected mark when there is exactly one. */
    var selectedMark: String?
        get() = selectedMarks.singleOrNull()
        set(value) {
            selectedMarks = setOfNotNull(value)
            lastSelected = value
        }
    var drag by mutableStateOf<Drag?>(null)
        private set
    val clips = mutableStateMapOf<String, Clip>()

    var playhead by mutableStateOf(0.0)
        private set
    var isPlaying by mutableStateOf(false)
        private set
    var loop by mutableStateOf<ClosedRange<Double>?>(null)
        private set
    var speed by mutableStateOf(1.0)
        private set
    var hear by mutableStateOf(Hear.BOTH)
    var splitEars by mutableStateOf(false)

    /** Time at the left edge of the lanes, and the zoom. */
    var viewStart by mutableStateOf(0.0)
        private set
    var pixelsPerSecond by mutableStateOf(10.0)
        private set
    private var viewWidth = 1000.0

    var showHelp by mutableStateOf(false)
    var message by mutableStateOf<String?>(null)
    var busy by mutableStateOf<String?>(null)
        private set

    /** True while a text field has the focus, so that letters are not taken as shortcuts. */
    var isTyping = false

    private var undo = listOf<Piece>()
    private var redo = listOf<Piece>()
    private val player = Player()

    /** The alignment for the playback thread, which must not touch the cached [lowerMap] of the UI thread. */
    @Volatile private var audibleMap = TimeMap(emptyList())

    /** The piece as it looks during a drag. */
    val preview: Piece? by derivedStateOf {
        val moving = drag
        if (moving == null) piece else piece?.moveMark(moving.trackId, moving.markId, moving.time)
    }

    /**
     * Upper time to lower time, as drawn. While a mark of the lower track is dragged, its waveform
     * stays where it is, so that the mark can be put on a visible spot; it is stretched on release.
     */
    val lowerMap: TimeMap by derivedStateOf {
        val source = if (drag?.trackId == lower) piece else preview
        val a = upper
        val b = lower
        if (source == null || a == null || b == null) TimeMap(emptyList()) else source.mapBetween(a, b)
    }

    /** First and last moment of the time axis. */
    val extent: ClosedRange<Double> by derivedStateOf {
        val inverse = lowerMap.inverse()
        val lowerClip = lower?.let { clips[it] }
        val start = if (lowerClip == null) 0.0 else minOf(0.0, inverse(0.0))
        val end = maxOf(upper?.let { clips[it] }?.duration ?: 0.0, lowerClip?.let { inverse(it.duration) } ?: 0.0)
        start..maxOf(end, start + 1.0)
    }

    fun toTrack(trackId: String, time: Double): Double = if (trackId == lower) lowerMap(time) else time

    fun toAxis(trackId: String, time: Double): Double = if (trackId == lower) lowerMap.inverse()(time) else time

    fun shownMarks(trackId: String): List<ShownMark> = preview?.shownMarks(trackId, partner(trackId)).orEmpty()

    private fun partner(trackId: String) = if (trackId == upper) lower else upper

    // Pieces and tracks

    fun createPiece(name: String) {
        if (name.isBlank() || busy != null) return
        val id = slug(name)
        if (id in files.list()) {
            message = "\"$id\" already exists"
            return
        }
        attempt("Could not create the piece") {
            files.save(id, Piece(name.trim()))
            pieces = files.list()
            openPiece(id)
        }
    }

    fun openPiece(id: String) {
        if (busy != null) return
        attempt("Could not open $id") {
            val opened = files.load(id)
            stop()
            upper = null
            lower = null
            clips.clear()
            pieceId = id
            piece = opened
            undo = emptyList()
            redo = emptyList()
            message = null
            show(opened.tracks.getOrNull(0)?.id, opened.tracks.getOrNull(1)?.id)
            seek(0.0)
        }
    }

    /** Shows a track in one of the lanes. Choosing the track of the other lane swaps them. */
    fun showUpper(id: String) = if (id == lower) show(id, upper) else show(id, lower)

    fun showLower(id: String?) = when (id) {
        lower -> show(upper, null)
        upper -> if (lower != null) show(lower, id) else Unit
        else -> show(upper, id)
    }

    private fun show(newUpper: String?, newLower: String?) {
        stop()
        val moment = if (newUpper != null && newUpper == lower) lowerMap(playhead) else playhead
        val upperChanged = newUpper != upper
        upper = newUpper
        lower = newLower
        active = active.takeIf { it != null && (it == newUpper || it == newLower) } ?: newUpper
        drag = null
        selectedMark = null
        loop = null
        playhead = moment
        clips.keys.retainAll(setOfNotNull(newUpper, newLower))
        for (id in listOfNotNull(newUpper, newLower)) loadClip(id, fitWhenDone = upperChanged || viewWidth <= 0)
    }

    private fun loadClip(id: String, fitWhenDone: Boolean) {
        if (id in clips) {
            if (fitWhenDone) fit()
            return
        }
        val track = piece?.track(id) ?: return
        val openPiece = pieceId
        scope.launch {
            try {
                val clip = withContext(Dispatchers.IO) { Clip(loadMono(files.audio(track.audio))) }
                if (pieceId == openPiece && (id == upper || id == lower)) {
                    clips[id] = clip
                    if (fitWhenDone) fit()
                }
            } catch (e: Exception) {
                message = "Could not read ${track.audio}: ${e.message}"
            } catch (e: OutOfMemoryError) {
                message = "Not enough memory for ${track.name}"
            }
        }
    }

    fun importTracks(sources: List<File>) {
        val id = pieceId ?: return
        if (busy != null) return
        val (audio, other) = sources.partition { it.extension.lowercase() in AUDIO_EXTENSIONS }
        val problems = other.map { "${it.name}: not a WAV, AIFF, MP3 or FLAC file" }.toMutableList()
        busy = "Importing…"
        scope.launch {
            try {
                for ((index, source) in audio.withIndex()) {
                    busy = "Importing ${index + 1} of ${audio.size}: ${source.name}"
                    try {
                        val taken = piece!!.tracks.map { it.id }
                        val (trackId, path) = files.newTrack(id, source.nameWithoutExtension, taken)
                        withContext(Dispatchers.IO) { convertToWav(source, files.audio(path)) }
                        change(piece!!.addTrack(Track(trackId, source.nameWithoutExtension, path)))
                        if (upper == null) show(trackId, null) else if (lower == null) show(upper, trackId)
                    } catch (e: Exception) {
                        problems += "${source.name}: ${e.message ?: e.javaClass.simpleName}"
                    }
                }
            } finally {
                busy = null
                message = problems.joinToString("\n").ifEmpty { null }
            }
        }
    }

    /** Takes a track out of the piece. Its audio file stays, so this can be undone. */
    fun removeTrack(id: String) {
        val current = piece ?: return
        change(current.removeTrack(id))
        if (message == null) message = "Removed the track and its marks. Ctrl+Z brings it back; the audio file was not deleted."
    }

    /** Makes a track the reference of the piece, or stops it being so. */
    fun toggleReference(id: String) {
        piece?.let { change(it.copy(reference = if (it.reference == id) null else id)) }
    }

    fun toggleDone(id: String) {
        piece?.let { change(it.setDone(id, !it.track(id).done)) }
    }

    // Marks

    /** Changes the piece, remembers the old one for undo and saves. */
    private fun change(new: Piece) {
        val old = piece ?: return
        if (new == old) return
        undo = undo + old
        redo = emptyList()
        replace(new)
    }

    fun undo() {
        val old = undo.lastOrNull() ?: return
        redo = redo + piece!!
        undo = undo.dropLast(1)
        replace(old)
    }

    fun redo() {
        val new = redo.lastOrNull() ?: return
        undo = undo + piece!!
        redo = redo.dropLast(1)
        replace(new)
    }

    private fun replace(new: Piece) {
        message = null
        // Leave a disappearing track while its alignment is still known.
        val ids = new.tracks.map { it.id }
        if (listOfNotNull(upper, lower).any { it !in ids }) {
            val left = listOfNotNull(upper, lower).filter { it in ids }
            show(left.firstOrNull() ?: ids.firstOrNull(), left.getOrNull(1))
        }
        piece = new
        updateAudibleMap()
        selectedMarks = selectedMarks.filter { id -> new.marks.any { it.id == id } }.toSet()
        attempt("NOT SAVED") { files.save(pieceId!!, new) }
    }

    fun addMark(trackId: String, axisTime: Double) {
        val added = piece?.addMark(trackId, toTrack(trackId, axisTime), partner(trackId))
        if (added == null) {
            message = "No mark can be added here: it must be between start and end, and not on another mark"
            return
        }
        change(added.first)
        active = trackId
        selectedMark = added.second
    }

    fun addMarkAtPlayhead() {
        active?.let { addMark(it, playhead) }
    }

    fun markStart() = markBoundary(START)

    fun markEnd() = markBoundary(END)

    private fun markBoundary(markId: String) {
        val id = active ?: return
        val time = toTrack(id, playhead)
        val placed = piece?.placeBoundary(id, markId, time)
        if (placed == null) {
            message = "The $markId cannot be here: other marks of this track are in the way"
            return
        }
        keepPlayheadIn(id, time) { change(placed) }
        selectedMark = markId
    }

    /** Puts the first mark that the active track still lacks at the playhead: tap along while listening. */
    fun placeNext() {
        val id = active ?: return
        val next = shownMarks(id).firstOrNull { !it.placed }
        if (next == null) {
            message = "This track has all marks of the piece"
            return
        }
        place(id, next.mark.id, toTrack(id, playhead))
    }

    /** Accepts the selected mark where it is shown, doubtful ones as right, or else the unmatched part here as checked. */
    fun acceptSelected() {
        val id = active ?: return
        val current = piece ?: return
        if (selectedMarks.isEmpty()) {
            val (trackId, part) = partHere() ?: return
            change(current.settle(trackId, part))
            return
        }
        if (selectedMarks.any { it in current.track(id).doubtful }) {
            change(current.trust(id, selectedMarks))
            return
        }
        val shown = shownMarks(id).firstOrNull { it.mark.id == selectedMark } ?: return
        if (!shown.placed) place(id, shown.mark.id, shown.time)
    }

    private fun place(trackId: String, markId: String, time: Double) {
        val moved = piece?.moveMark(trackId, markId, time) ?: return
        val actual = moved.track(trackId).times[markId]
        if (actual == null || abs(actual - time) > 1e-9) {
            message = "The mark cannot be here: it would pass another mark of this track"
            return
        }
        keepPlayheadIn(trackId, time) { change(moved) }
        selectedMark = markId
    }

    /** Restretching the lower track moves its sound along the axis; keeps a paused playhead on the same sound. */
    private fun keepPlayheadIn(trackId: String, time: Double, action: () -> Unit) {
        action()
        if (!isPlaying) playhead = toAxis(trackId, time)
    }

    fun nudgeSelected(seconds: Double) {
        val id = active ?: return
        val mark = selectedMark ?: return
        val shown = shownMarks(id).firstOrNull { it.mark.id == mark } ?: return
        piece?.let { change(it.moveMark(id, mark, shown.time + seconds)) }
    }

    fun toggleSelected(markId: String) {
        selectedMarks = if (markId in selectedMarks) selectedMarks - markId else selectedMarks + markId
        lastSelected = markId
    }

    /** Adds all marks from the last selected one up to [markId] to the selection. */
    fun selectUpTo(markId: String) {
        val ids = piece?.marks.orEmpty().map { it.id }
        val from = ids.indexOf(lastSelected).takeIf { it >= 0 } ?: ids.indexOf(markId)
        val to = ids.indexOf(markId)
        selectedMarks = selectedMarks + ids.subList(minOf(from, to), maxOf(from, to) + 1)
        lastSelected = markId
    }

    /** Takes the selected marks out of the active track, so that they can be placed again. */
    fun unplaceSelected() {
        val id = active ?: return
        val current = piece ?: return
        if (selectedMarks.isEmpty()) return
        if (selectedMarks.none { it in current.track(id).times }) {
            message = "This track does not have the selected marks yet. Shift+Del deletes them from all tracks."
            return
        }
        change(current.unplace(id, selectedMarks))
    }

    /** Deletes the selected marks from all tracks. */
    fun removeSelected() {
        piece?.let { change(selectedMarks.fold(it, Piece::removeMark)) }
    }

    fun setMeasure(text: String) {
        val mark = selectedMark ?: return
        val measure = text.trim().replace(',', '.').toDoubleOrNull()?.takeIf { it.isFinite() }
        if (measure == null && text.isNotBlank()) {
            message = "\"$text\" is not a number"
            return
        }
        val changed = piece?.setMeasure(mark, measure)
        if (changed == null) message = "Measures cannot go backwards" else change(changed)
    }

    fun dragTo(trackId: String, markId: String, time: Double) {
        drag = Drag(trackId, markId, time)
    }

    fun drop() {
        val dropped = preview
        drag = null
        if (dropped != null) change(dropped)
    }

    fun cancelDrag() {
        drag = null
    }

    // Estimating marks

    /** Why the lower marks cannot be estimated now, or null when they can. */
    val estimateObstacle: String? by derivedStateOf {
        val a = piece?.tracks?.firstOrNull { it.id == upper }
        val b = piece?.tracks?.firstOrNull { it.id == lower }
        when {
            a == null || b == null -> "Show two tracks first"
            listOf(a, b).any { START !in it.times || END !in it.times } -> "Place start and end in both tracks first"
            a.id !in clips || b.id !in clips -> "The recordings are still loading"
            else -> null
        }
    }

    /** Places the lower marks between start and end where the sound matches the upper marks. */
    fun estimateAll() {
        val times = upper?.let { piece?.track(it)?.times } ?: return
        estimate((times[START] ?: 0.0)..(times[END] ?: 0.0), askOthers = true)
    }

    /** The same for the marks inside the loop, leaving all others where they are. */
    fun estimateSegment() {
        val region = loop
        if (region == null) message = "Drag across a part first, to select the marks to estimate" else estimate(region)
    }

    /** With [askOthers], checks and improves the answer with the help of the other finished tracks. */
    private fun estimate(region: ClosedRange<Double>, askOthers: Boolean = false) {
        if (busy != null) return
        estimateObstacle?.let {
            message = it
            return
        }
        val before = piece ?: return
        val a = before.track(upper ?: return)
        val b = before.track(lower ?: return)
        // The nearest marks around the region that both tracks have are taken as correct.
        val shared = before.marks.map { it.id }.filter { it in a.times && it in b.times }
        val left = shared.lastOrNull { a.times.getValue(it) <= region.start + 1e-6 } ?: START
        val right = shared.firstOrNull { a.times.getValue(it) >= region.endInclusive - 1e-6 } ?: END
        val from = a.times.getValue(left)
        val to = a.times.getValue(right)
        val wanted = a.times.filterValues { it > from && it < to && it in region }
        if (wanted.isEmpty()) {
            message = "The upper track has no marks inside this part"
            return
        }
        val clipA = clips.getValue(a.id)
        val clipB = clips.getValue(b.id)
        val others = before.tracks.filter { askOthers && it.id != a.id && it.id != b.id && START in it.times && END in it.times }
        busy = "Estimating ${wanted.size} marks…" + if (others.isEmpty()) "" else " Other tracks used for checking: ${others.size}."
        scope.launch {
            try {
                val ids = wanted.keys.toList()
                val estimates = withContext(Dispatchers.Default) {
                    estimate(
                        ids.map(wanted::getValue),
                        Listened(clipA.samples, from..to),
                        Listened(clipB.samples, b.times.getValue(left)..b.times.getValue(right)),
                        others.asSequence().map {
                            Listened(loadMono(files.audio(it.audio)), it.times.getValue(START)..it.times.getValue(END))
                        },
                    )
                }
                val times = ids.zip(estimates.map { it.time }).toMap()
                val doubtful = ids.filterIndexed { index, _ -> estimates[index].doubt > MAX_DOUBT }.toSet()
                if (piece !== before) {
                    message = "The marks changed during the estimate, so it was not used. Try again."
                } else {
                    change(before.placeMarks(b.id, times, doubtful))
                    if (lower == b.id) {
                        active = b.id
                        selectedMark = null
                    }
                    if (message == null) message = "Estimated ${wanted.size} marks in the lower track. " +
                        (if (doubtful.isEmpty()) "None is in doubt. " else "${doubtful.size} are in doubt (purple): press G to hear them one by one. ") +
                        "Ctrl+Z brings the old marks back."
                }
            } catch (e: Exception) {
                message = "Could not estimate: ${e.message}"
            } catch (e: OutOfMemoryError) {
                message = "Not enough memory for this estimate"
            } finally {
                busy = null
            }
        }
    }

    /** Why marks cannot be placed automatically now, or null when they can. */
    val placementObstacle: String? by derivedStateOf {
        val tracks = piece?.tracks.orEmpty()
        val reference = tracks.firstOrNull { it.id == piece?.reference }
        fun ready(track: Track) = START in track.times && END in track.times
        when {
            reference == null -> "Flag one track as the reference first"
            !ready(reference) -> "Place start and end in the reference first"
            tracks.none { it.id != reference.id && ready(it) } -> "Place start and end in another track first"
            tracks.any { it.done } -> "Switch off Done for ${tracks.first { it.done }.name} first: its marks would be replaced"
            else -> null
        }
    }

    /**
     * Replaces all marks between start and end, in the reference and every other track that has a
     * start and end, by as few as keep interpolation within [tolerance] seconds.
     */
    fun placeAutomatically(tolerance: Double) {
        if (busy != null) return
        placementObstacle?.let {
            message = it
            return
        }
        val before = piece ?: return
        val reference = before.track(before.reference ?: return)
        val others = before.tracks.filter { it.id != reference.id && START in it.times && END in it.times }
        busy = "Comparing ${others.size + 1} tracks and placing marks…"
        scope.launch {
            try {
                val placement = withContext(Dispatchers.Default) {
                    fun listen(track: Track) =
                        Listened(loadMono(files.audio(track.audio)), track.times.getValue(START)..track.times.getValue(END))
                    placeMarks(listen(reference), others.map { listen(it) }, tolerance)
                }
                if (piece !== before) {
                    message = "The marks changed in the meantime, so nothing was placed. Try again."
                    return@launch
                }
                val times = others.map { it.id }.zip(placement.others).toMap() + (reference.id to placement.times)
                val unmatched = others.map { it.id }.zip(placement.gaps).toMap()
                    .mapValues { (_, gaps) -> gaps.map { Part(it.start, it.endInclusive) } }
                change(before.replaceMarks(placement.times.size, times, unmatched))
                if (upper != reference.id) showUpper(reference.id)
                if (message == null) {
                    message = "Placed ${placement.times.size} marks. Parts that could not be matched have an orange band: " +
                        "show each track as lower and press G to go through them. Ctrl+Z brings the old marks back."
                }
            } catch (e: Exception) {
                message = "Could not place marks: ${e.message}"
            } catch (e: OutOfMemoryError) {
                message = "Not enough memory to compare these tracks"
            } finally {
                busy = null
            }
        }
    }

    /** The unmatched parts of the tracks on screen, on the time axis. */
    val unmatchedOnAxis: List<ClosedRange<Double>> by derivedStateOf {
        listOfNotNull(upper, lower).flatMap { id ->
            piece?.tracks?.firstOrNull { it.id == id }?.unmatched.orEmpty().map { toAxis(id, it.from)..toAxis(id, it.to) }
        }
    }

    /** The unmatched part that is being repeated, or else the one at the playhead. */
    private fun partHere(): Pair<String, Part>? {
        val parts = listOfNotNull(lower, upper).flatMap { id -> piece!!.track(id).unmatched.map { id to it } }
        fun axis(part: Pair<String, Part>) = toAxis(part.first, part.second.from)..toAxis(part.first, part.second.to)
        val region = loop
        return parts.firstOrNull { region != null && axis(it).start in region && axis(it).endInclusive in region }
            ?: parts.firstOrNull { playhead in axis(it) }
    }

    /** Goes to the next doubtful mark or unmatched part after this one, and repeats the sound around it. */
    fun checkNext() {
        val current = piece ?: return
        val id = listOfNotNull(active, lower, upper).firstOrNull { current.track(it).run { doubtful.isNotEmpty() || unmatched.isNotEmpty() } }
        if (id == null) {
            message = "Nothing left to check in these tracks"
            return
        }
        val marks = shownMarks(id)
        val stops = marks.filter { it.doubtful }.map { it.time to it.mark.id } + current.track(id).unmatched.map { it.from to null }
        val reached = marks.firstOrNull { active == id && it.mark.id == selectedMark }?.time
            ?: partHere()?.takeIf { it.first == id }?.second?.from
            ?: toTrack(id, playhead)
        val ordered = stops.sortedBy { it.first }
        val (time, markId) = ordered.firstOrNull { it.first > reached + 1e-6 } ?: ordered.first()
        active = id
        selectedMark = markId
        val part = current.track(id).unmatched.firstOrNull { markId == null && it.from == time }
        val from = toAxis(id, time) - 1.0
        val to = if (part == null) from + 2.5 else toAxis(id, part.to) + 1.0
        if (to - from > visibleSeconds) zoom(visibleSeconds / (to - from) / 1.2)
        if (from < viewStart || to > viewStart + visibleSeconds) moveView((from + to - visibleSeconds) / 2)
        loopOver(from..to)
        playhead = from
        play()
    }

    // Playback

    fun togglePlay() = if (isPlaying) stop() else play()

    fun play() {
        val a = upper ?: return
        val b = lower
        val voices = buildList {
            clips[a]?.let { clip ->
                add(Voice(clip, { volume(Hear.UPPER, left = true) }, { volume(Hear.UPPER, left = false) }) { it })
            }
            if (b != null) clips[b]?.let { clip ->
                add(Voice(clip, { volume(Hear.LOWER, left = true) }, { volume(Hear.LOWER, left = false) }) { audibleMap(it) })
            }
        }
        if (voices.isEmpty()) return
        updateAudibleMap()
        val region = loop
        val start = when {
            region != null && playhead !in region -> region.start
            region == null && playhead >= extent.endInclusive - 0.05 -> extent.start
            else -> playhead
        }
        playhead = start
        player.play(voices, Course(start, extent.endInclusive, region, speed))
        isPlaying = true
    }

    private fun updateAudibleMap() {
        val a = upper ?: return
        val b = lower ?: return
        audibleMap = piece?.mapBetween(a, b) ?: return
    }

    private fun volume(voice: Hear, left: Boolean): Float = when {
        lower == null -> 1f
        hear != Hear.BOTH -> if (hear == voice) 1f else 0f
        splitEars -> if (left == (voice == Hear.UPPER)) 1f else 0f
        else -> 0.7f
    }

    fun stop() {
        player.stop()
        isPlaying = false
    }

    /** Follows the sound; called for every frame while playing. */
    fun tick() {
        if (!isPlaying) return
        player.position?.let { playhead = it }
        val view = viewWidth / pixelsPerSecond
        if (playhead !in viewStart..viewStart + view) moveView(playhead - 0.05 * view)
        if (!player.isPlaying) {
            player.failure?.let { message = "Cannot play sound: ${it.message}" }
            stop()
        }
    }

    private fun restartIfPlaying() {
        if (isPlaying) play()
    }

    fun seek(time: Double) {
        playhead = time.coerceIn(extent.start, extent.endInclusive)
        if (loop?.let { playhead !in it } == true) loop = null
        restartIfPlaying()
    }

    fun changeSpeed(value: Double) {
        speed = value
        restartIfPlaying()
    }

    fun loopOver(region: ClosedRange<Double>?) {
        loop = region?.takeIf { it.endInclusive - it.start >= 0.05 }
        restartIfPlaying()
    }

    /** Shows a loop that is still being dragged out; [finishLoopSelection] puts it to use. */
    fun selectLoop(region: ClosedRange<Double>) {
        loop = region
    }

    /** Also selects the marks inside, so that a part can be cleared and done again. */
    fun finishLoopSelection() {
        loopOver(loop)
        val id = active
        val region = loop
        if (id != null && region != null) {
            selectedMarks = shownMarks(id).filter { toAxis(id, it.time) in region }.map { it.mark.id }.toSet()
            lastSelected = selectedMarks.lastOrNull()
        }
        loop?.let { if (!isPlaying) playhead = it.start }
    }

    /** Repeats the part between the marks on either side of the playhead. */
    fun loopSegment() {
        val id = upper ?: return
        val times = shownMarks(id).map { it.time }
        val from = times.lastOrNull { it <= playhead } ?: extent.start
        val to = times.firstOrNull { it > playhead } ?: extent.endInclusive
        loopOver(from..to)
        if (!isPlaying) play()
    }

    /** Repeats a few seconds around the selected mark. */
    fun loopAroundMark() {
        val id = active ?: return
        val shown = shownMarks(id).firstOrNull { it.mark.id == selectedMark } ?: return
        val time = toAxis(id, shown.time)
        loopOver(time - 1.0..time + 1.5)
        playhead = time - 1.0
        play()
    }

    // View

    fun resizeView(width: Double) {
        if (width == viewWidth) return
        val showsAll = viewWidth / pixelsPerSecond >= extent.endInclusive - extent.start
        viewWidth = width
        if (showsAll) fit() else moveView(viewStart)
    }

    val visibleSeconds: Double get() = viewWidth / pixelsPerSecond

    fun fit() {
        pixelsPerSecond = viewWidth / (extent.endInclusive - extent.start)
        viewStart = extent.start
    }

    /** Zooms, keeping the moment [at] where it is on screen. */
    fun zoom(factor: Double, at: Double = playhead.coerceIn(viewStart, viewStart + visibleSeconds)) {
        val lowest = viewWidth / (extent.endInclusive - extent.start)
        val new = (pixelsPerSecond * factor).coerceIn(lowest, maxOf(lowest, 5000.0))
        val x = (at - viewStart) * pixelsPerSecond
        pixelsPerSecond = new
        moveView(at - x / new)
    }

    fun moveView(start: Double) {
        viewStart = start.coerceIn(extent.start, maxOf(extent.start, extent.endInclusive - visibleSeconds))
    }

    private inline fun attempt(problem: String, action: () -> Unit) {
        try {
            action()
        } catch (e: Exception) {
            message = "$problem: ${e.message}"
        }
    }
}
