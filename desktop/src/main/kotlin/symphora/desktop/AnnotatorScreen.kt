package symphora.desktop

import androidx.compose.foundation.VerticalScrollbar
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.defaultScrollbarStyle
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.rememberScrollbarAdapter
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.key
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEvent
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isCtrlPressed
import androidx.compose.ui.input.key.isShiftPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun AnnotatorScreen(state: Annotator, chooseFiles: () -> Unit) {
    LaunchedEffect(state.isPlaying) {
        while (state.isPlaying) withFrameNanos { state.tick() }
    }
    Row(Modifier.fillMaxSize().background(Colors.background)) {
        Sidebar(state, chooseFiles)
        Column(Modifier.weight(1f).fillMaxHeight()) {
            Toolbar(state)
            Overview(state)
            Ruler(state)
            if (state.showHelp) {
                Help(state, Modifier.weight(1f).fillMaxWidth())
            } else if (state.lanes.isEmpty()) {
                val hint = if (state.piece == null) "Open or create a piece on the left." else "Add recordings of this piece, or drop audio files here."
                Label(hint, Modifier.weight(1f).padding(24.dp), Colors.faint)
            } else {
                Lanes(state, Modifier.weight(1f).fillMaxWidth())
            }
            StatusBar(state)
        }
    }
}

private val lowestLane = 130.dp

/** The reference stays in sight; the other lanes scroll when they do not fit. */
@Composable
private fun Lanes(state: Annotator, modifier: Modifier) = BoxWithConstraints(modifier) {
    val available = maxHeight
    val lanes = state.lanes
    val height = maxOf(available / lanes.size, lowestLane)
    val scroll = rememberScrollState()
    val density = LocalDensity.current
    // Brings the active lane into view when it is chosen in another way than by clicking it.
    LaunchedEffect(state.active, lanes.size) {
        val index = lanes.indexOf(state.active) - 1
        if (index >= 0) with(density) {
            val top = (height * index).roundToPx()
            val bottom = (height * (index + 2) - available).roundToPx()
            if (scroll.value > top) scroll.animateScrollTo(top) else if (scroll.value < bottom) scroll.animateScrollTo(bottom)
        }
    }
    Column {
        LaneWithTitle(state, lanes.first(), Modifier.height(height))
        Box(Modifier.weight(1f)) {
            Column(Modifier.verticalScroll(scroll)) {
                for (id in lanes.drop(1)) key(id) { LaneWithTitle(state, id, Modifier.height(height)) }
            }
            if (height * lanes.size > available + 1.dp) {
                val style = defaultScrollbarStyle().copy(unhoverColor = Colors.faint.copy(alpha = 0.5f), hoverColor = Colors.faint)
                VerticalScrollbar(rememberScrollbarAdapter(scroll), Modifier.align(Alignment.CenterEnd).fillMaxHeight(), style = style)
            }
        }
    }
}

@Composable
private fun LaneWithTitle(state: Annotator, trackId: String, modifier: Modifier) {
    val active = state.active == trackId
    // Drawn over the lane, so that its time axis stays in line with the ruler.
    val border = Modifier.drawWithContent {
        drawContent()
        val line = 2.dp.toPx()
        if (active) drawRect(Colors.editing, Offset(line / 2, line / 2), Size(size.width - line, size.height - line), style = Stroke(line))
    }
    Column(modifier.fillMaxWidth().then(border)) {
        LaneTitle(state, trackId)
        val color = if (trackId == state.reference) Colors.referenceWave else Colors.trackWave
        Lane(state, trackId, if (active) color else color.copy(alpha = 0.65f), Modifier.weight(1f).fillMaxWidth())
    }
}

@Composable
private fun Sidebar(state: Annotator, chooseFiles: () -> Unit) {
    Column(
        Modifier.width(230.dp).fillMaxHeight().background(Colors.panel).verticalScroll(rememberScrollState()).padding(10.dp),
        Arrangement.spacedBy(6.dp),
    ) {
        Label("Pieces", color = Colors.faint)
        for (id in state.pieces) {
            Button(id, chosen = id == state.pieceId, modifier = Modifier.fillMaxWidth()) { state.openPiece(id) }
        }
        Field(state, "", "New piece, then Enter", Modifier.fillMaxWidth(), clearOnEnter = true) { state.createPiece(it) }

        val piece = state.piece ?: return@Column
        Spacer(Modifier.height(10.dp))
        Label("Tracks", color = Colors.faint)
        for (track in piece.tracks.sortedBy { it.id != piece.reference }) {
            Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
                Label(track.name, color = if (track.done) Colors.doneText else Colors.text, lines = 2)
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
                    Button("Edit", chosen = state.active == track.id) { state.activate(track.id) }
                    if (track.id != piece.reference) {
                        Button("Visible", chosen = track.id in state.lanes) { state.toggleVisible(track.id) }
                    }
                    Button("Remove") { state.removeTrack(track.id) }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Button("Reference", chosen = piece.reference == track.id, chosenColor = Colors.reference) { state.makeReference(track.id) }
                    Button("Done", chosen = track.done, chosenColor = Colors.done) { state.toggleDone(track.id) }
                }
                val toCheck = track.doubtful.size + track.unmatched.size
                Label(
                    "${track.times.size} of ${piece.marks.size} marks" + if (toCheck > 0) " · $toCheck to check" else "",
                    color = if (toCheck > 0) Colors.doubtful else Colors.faint,
                    size = 11.sp,
                )
            }
        }
        Button("Add recordings…", enabled = state.busy == null, modifier = Modifier.fillMaxWidth(), onClick = chooseFiles)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Toolbar(state: Annotator) {
    FlowRow(
        Modifier.fillMaxWidth().background(Colors.panel).padding(8.dp),
        Arrangement.spacedBy(5.dp),
        Arrangement.spacedBy(5.dp),
    ) {
        Button(if (state.isPlaying) "Pause (Space)" else "Play (Space)", chosen = state.isPlaying) { state.togglePlay() }
        for (speed in listOf(0.5, 0.75, 1.0)) Button("${(speed * 100).toInt()}%", chosen = state.speed == speed) { state.changeSpeed(speed) }
        Button("Loop segment (L)") { state.loopSegment() }
        if (state.lanes.size > 1) {
            Spacer(Modifier.width(8.dp))
            for (hear in Hear.entries) {
                Button("Hear " + hear.name.lowercase(), chosen = state.hear == hear) { state.hear = hear }
            }
        }
        Spacer(Modifier.width(8.dp))
        Button("Start (S)") { state.markStart() }
        Button("End (E)") { state.markEnd() }
        Button("Add mark (M)") { state.addMarkAtPlayhead() }
        Button("Place next (N)") { state.placeNext() }
        val selected = state.selectedMarks.size
        Button(if (selected > 1) "Clear $selected marks (Del)" else "Clear mark (Del)", enabled = selected > 0) { state.unplaceSelected() }
    }
}

@Composable
private fun LaneTitle(state: Annotator, trackId: String) {
    val track = state.piece?.tracks?.firstOrNull { it.id == trackId } ?: return
    val active = state.active == trackId
    Row(
        Modifier.fillMaxWidth()
            .focusProperties { canFocus = false }
            .clickable { state.activate(trackId) }
            .padding(horizontal = 8.dp, vertical = 3.dp),
        Arrangement.spacedBy(10.dp),
    ) {
        if (trackId == state.reference) Label("Reference", color = Colors.referenceText, size = 12.sp)
        if (active) Label("Editing", color = Colors.editing, size = 12.sp)
        val loading = if (state.clips[trackId] == null) " · loading…" else ""
        Label(track.name + loading, color = if (active) Colors.text else Colors.faint, size = 12.sp)
        if (track.done) Label("Done", color = Colors.doneText, size = 12.sp)
    }
}

@Composable
private fun StatusBar(state: Annotator) {
    Row(
        Modifier.fillMaxWidth().background(Colors.panel).padding(8.dp),
        Arrangement.spacedBy(10.dp),
        Alignment.CenterVertically,
    ) {
        Label(clock(state.playhead), Modifier.width(64.dp))
        val mark = state.piece?.marks?.firstOrNull { it.id == state.selectedMark }
        if (mark != null) {
            val measure = mark.measure?.toString()?.removeSuffix(".0") ?: ""
            Label("Measure of mark:")
            key(mark.id) { Field(state, measure, "e.g. 42.5", Modifier.width(80.dp)) { state.setMeasure(it) } }
        }
        val help = if (state.selectedMarks.size > 1) {
            "${state.selectedMarks.size} marks selected · Ctrl+click: add or remove one · Shift+click: select up to there · Del: clear them in this track, to place them again"
        } else if (mark != null && mark.id in state.piece?.tracks?.firstOrNull { it.id == state.active }?.doubtful.orEmpty()) {
            "This estimate is in doubt · Enter: it is right · Drag or , and . : correct it · G: next one"
        } else if (mark == null) {
            "Orange band: not matched, check by ear · G: next one · Enter: this one is fine".takeIf { state.active?.let { state.unmatchedIn(it).isNotEmpty() } == true } ?:
                "Double-click: add mark · Drag a mark: move it · Drag elsewhere: loop that part and select its marks · Wheel: zoom · Shift+wheel: scroll"
        } else {
            "Drag or , and . : move mark (Shift: finer) · Enter: accept a dashed mark · Ctrl+click or Shift+click: select more · Esc: deselect"
        }
        val message = state.busy ?: state.message
        Label(message ?: help, Modifier.weight(1f), if (message == null) Colors.faint else Colors.selected, lines = 4)
    }
}

/** Handles a shortcut; returns whether the key was one. */
fun shortcut(state: Annotator, event: KeyEvent): Boolean {
    if (state.isTyping || event.type != KeyEventType.KeyDown) return false
    val fine = event.isShiftPressed
    if (event.isCtrlPressed) {
        when (event.key) {
            Key.Z -> if (fine) state.redo() else state.undo()
            Key.Y -> state.redo()
            Key.D -> state.estimateAll()
            else -> return false
        }
        return true
    }
    when (event.key) {
        Key.Spacebar -> state.togglePlay()
        Key.S -> state.markStart()
        Key.E -> state.markEnd()
        Key.M -> state.addMarkAtPlayhead()
        Key.N -> state.placeNext()
        Key.L -> state.loopSegment()
        Key.P -> state.loopAroundMark()
        Key.F -> state.fit()
        Key.D -> state.estimateSegment()
        Key.G -> state.checkNext()
        Key.F1 -> state.showHelp = true
        Key.Enter -> state.acceptSelected()
        Key.Delete, Key.Backspace -> if (fine) state.removeSelected() else state.unplaceSelected()
        Key.Comma -> state.nudgeSelected(if (fine) -0.001 else -0.01)
        Key.Period -> state.nudgeSelected(if (fine) 0.001 else 0.01)
        Key.DirectionLeft -> state.seek(state.playhead - if (fine) 0.1 else 1.0)
        Key.DirectionRight -> state.seek(state.playhead + if (fine) 0.1 else 1.0)
        Key.DirectionUp -> state.activateNeighbour(-1)
        Key.DirectionDown -> state.activateNeighbour(1)
        Key.Escape -> if (state.showHelp) state.showHelp = false else {
            state.cancelDrag()
            state.selectedMark = null
            state.loopOver(null)
        }
        else -> return false
    }
    return true
}
