package symphora.desktop

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.focus.FocusManager
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerInputScope
import androidx.compose.ui.input.pointer.isCtrlPressed
import androidx.compose.ui.input.pointer.isShiftPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.pow
import symphora.core.END
import symphora.core.Mark
import symphora.core.START
import symphora.core.ShownMark
import symphora.desktop.audio.Clip

private const val GRAB_DISTANCE = 7
private const val DRAG_SLOP = 3
private const val DOUBLE_CLICK_MILLIS = 350L

/** A waveform with its marks, drawn on the shared time axis. */
@Composable
fun Lane(state: Annotator, trackId: String, color: Color, modifier: Modifier = Modifier) {
    val measurer = rememberTextMeasurer()
    val focus = LocalFocusManager.current
    val currentTrack by rememberUpdatedState(trackId)
    Box(
        modifier
            .background(if (state.active == trackId) Color(0xFF1F2329) else Colors.background)
            .clipToBounds()
            .onSizeChanged { state.resizeView(it.width.toDouble()) }
            .pointerInput(state) { laneGestures(state, { currentTrack }, focus, measurer) }
            .pointerInput(state) { scrollGestures(state) },
    ) {
        Canvas(Modifier.fillMaxSize()) {
            for (part in state.unmatchedIn(trackId)) drawUnmatched(state.xOf(part.start), state.xOf(part.endInclusive))
            state.clips[trackId]?.let { drawWave(it, color) { x -> state.toTrack(trackId, state.viewStart + x / state.pixelsPerSecond) } }
            drawMarks(state, trackId, measurer)
        }
        // Drawn apart, so that a moving playhead does not redraw the waveform.
        Canvas(Modifier.fillMaxSize()) {
            state.loop?.let {
                val from = state.xOf(it.start)
                drawRect(Colors.loop, Offset(from, 0f), Size(state.xOf(it.endInclusive) - from, size.height))
            }
            val x = state.xOf(state.playhead)
            drawLine(Colors.playhead, Offset(x, 0f), Offset(x, size.height), 1.5f)
        }
    }
}

private fun Annotator.xOf(time: Double) = ((time - viewStart) * pixelsPerSecond).toFloat()

/** A band behind the waveform, with a solid edge that stays visible when the waveform fills the lane. */
private fun DrawScope.drawUnmatched(from: Float, to: Float) {
    val edge = 5.dp.toPx()
    drawRect(Colors.unmatched.copy(alpha = 0.3f), Offset(from, 0f), Size(to - from, size.height))
    drawRect(Colors.unmatched, Offset(from, size.height - edge), Size(to - from, edge))
}

internal inline fun DrawScope.drawWave(clip: Clip, color: Color, timeAt: (Double) -> Double) {
    if (clip.peak == 0f) return
    val middle = size.height / 2
    val scale = middle * 0.92f / clip.peak
    var from = timeAt(0.0)
    for (x in 0 until ceil(size.width).toInt()) {
        val to = timeAt(x + 1.0)
        clip.extremes(from, to)?.let { range ->
            val top = middle - range.endInclusive * scale
            val bottom = middle - range.start * scale
            drawRect(color, Offset(x.toFloat(), top), Size(1f, maxOf(1f, bottom - top)))
        }
        from = to
    }
}

fun nameOf(mark: Mark, index: Int): String {
    val name = when (mark.id) {
        START -> "start"
        END -> "end"
        else -> "$index"
    }
    return if (mark.measure == null) name else "$name · m${mark.measure.toString().removeSuffix(".0")}"
}

private class PlacedLabel(val shown: ShownMark, val x: Float, val text: TextLayoutResult?) {
    val width get() = if (text == null) 0f else text.size.width + 8f
    val height get() = if (text == null) 0f else text.size.height + 2f
}

/** The marks on screen from left to right, with a label where there is room for one. */
private fun layOutMarks(state: Annotator, trackId: String, measurer: TextMeasurer, laneWidth: Int): List<PlacedLabel> {
    val marks = state.piece?.marks.orEmpty()
    var labelsEnd = Float.NEGATIVE_INFINITY
    return state.shownMarks(trackId).mapNotNull { shown ->
        val x = state.xOf(state.toAxis(trackId, shown.time))
        if (x < -100 || x > laneWidth + 10) return@mapNotNull null
        if (shown.mark.id !in state.selectedMarks && x <= labelsEnd) return@mapNotNull PlacedLabel(shown, x, null)
        val name = nameOf(shown.mark, marks.indexOf(shown.mark)) + if (!shown.placed) " ?" else if (shown.doubtful) " !" else ""
        PlacedLabel(shown, x, measurer.measure(name, TextStyle(Color.Black, 11.sp))).also { labelsEnd = x + it.width + 2 }
    }
}

private fun DrawScope.drawMarks(state: Annotator, trackId: String, measurer: TextMeasurer) {
    for (label in layOutMarks(state, trackId, measurer, size.width.toInt())) {
        val x = label.x
        val placed = label.shown.placed
        val selected = label.shown.mark.id in state.selectedMarks
        val color = if (selected) Colors.selected else if (label.shown.doubtful) Colors.doubtful else Colors.mark
        val dashes = if (placed) null else PathEffect.dashPathEffect(floatArrayOf(6f, 6f))
        val width = if (selected && state.active == trackId) 2.5f else 1.2f
        drawLine(color.copy(alpha = if (placed) 0.9f else 0.6f), Offset(x, 0f), Offset(x, size.height), width, pathEffect = dashes)
        if (label.text != null) {
            drawRect(color.copy(alpha = if (placed) 1f else 0.6f), Offset(x, 0f), Size(label.width, label.height))
            drawText(label.text, topLeft = Offset(x + 4, 1f))
        }
    }
}

/**
 * On a mark or its label: click selects, Ctrl+click and Shift+click select more, drag moves.
 * Elsewhere: click seeks and deselects, double-click adds a mark, drag
 * chooses a part to repeat and selects the marks in it.
 */
private suspend fun PointerInputScope.laneGestures(state: Annotator, track: () -> String, focus: FocusManager, measurer: TextMeasurer) {
    var lastClickTime = 0L
    var lastClickX = 0f
    awaitEachGesture {
        val down = awaitFirstDown()
        val trackId = track()
        focus.clearFocus()
        state.activate(trackId)
        fun timeAt(x: Float) = state.viewStart + x / state.pixelsPerSecond

        val downX = down.position.x
        val downTime = timeAt(downX)
        val labels = layOutMarks(state, trackId, measurer, size.width)
        val grabbed = labels.lastOrNull { downX in it.x..it.x + it.width && down.position.y <= it.height }
            ?: labels.filter { abs(it.x - downX) <= GRAB_DISTANCE.dp.toPx() }.minByOrNull { abs(it.x - downX) }
        val markId = grabbed?.shown?.mark?.id
        val modifiers = currentEvent.keyboardModifiers
        if (modifiers.isCtrlPressed || modifiers.isShiftPressed) {
            // A near miss does nothing, so that it does not lose the selection.
            if (markId != null) if (modifiers.isShiftPressed) state.selectUpTo(markId) else state.toggleSelected(markId)
            return@awaitEachGesture
        }
        if (markId != null) state.selectedMark = markId

        var dragging = false
        var x = downX
        var released = false
        while (true) {
            val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
            if (change.isConsumed) break
            x = change.position.x
            if (abs(x - downX) > DRAG_SLOP.dp.toPx()) dragging = true
            if (dragging) {
                if (grabbed != null) {
                    val time = timeAt(grabbed.x + x - downX)
                    state.dragTo(trackId, grabbed.shown.mark.id, state.toTrack(trackId, time))
                } else {
                    val time = timeAt(x)
                    state.selectLoop(minOf(downTime, time)..maxOf(downTime, time))
                }
            }
            change.consume()
            if (!change.pressed) {
                released = true
                break
            }
        }
        when {
            !released -> state.cancelDrag()
            dragging && grabbed != null -> state.drop()
            dragging -> state.finishLoopSelection()
            grabbed != null -> Unit
            down.uptimeMillis - lastClickTime < DOUBLE_CLICK_MILLIS && abs(downX - lastClickX) < GRAB_DISTANCE.dp.toPx() ->
                state.addMark(trackId, downTime)
            else -> {
                lastClickTime = down.uptimeMillis
                lastClickX = downX
                state.selectedMark = null
                state.loopOver(null)
                state.seek(downTime)
            }
        }
    }
}

/** Wheel zooms around the pointer; Shift+wheel or a sideways scroll moves. */
private suspend fun PointerInputScope.scrollGestures(state: Annotator) = awaitPointerEventScope {
    while (true) {
        val event = awaitPointerEvent()
        if (event.type != PointerEventType.Scroll) continue
        val change = event.changes.first()
        val delta = change.scrollDelta
        if (event.keyboardModifiers.isShiftPressed || abs(delta.x) > abs(delta.y)) {
            state.moveView(state.viewStart + (delta.x + delta.y) * 0.1 * state.visibleSeconds)
        } else {
            state.zoom(1.25.pow(-delta.y.toDouble()), state.viewStart + change.position.x / state.pixelsPerSecond)
        }
        change.consume()
    }
}

/** The whole reference, with the visible part outlined. Click or drag to go somewhere. */
@Composable
fun Overview(state: Annotator, modifier: Modifier = Modifier) {
    Canvas(
        modifier.fillMaxWidth().height(36.dp).background(Colors.panel).clipToBounds().pointerInput(state) {
            awaitEachGesture {
                val down = awaitFirstDown()
                var x = down.position.x
                while (true) {
                    val length = state.extent.endInclusive - state.extent.start
                    state.moveView(state.extent.start + x / size.width * length - state.visibleSeconds / 2)
                    val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                    if (!change.pressed) break
                    x = change.position.x
                }
            }
        },
    ) {
        val start = state.extent.start
        val scale = size.width / (state.extent.endInclusive - start)
        for (part in state.active?.let { state.unmatchedIn(it) }.orEmpty()) {
            drawUnmatched(((part.start - start) * scale).toFloat(), ((part.endInclusive - start) * scale).toFloat())
        }
        state.reference?.let { state.clips[it] }?.let { clip ->
            drawWave(clip, Colors.referenceWave.copy(alpha = 0.5f)) { x -> start + x / scale }
        }
        val left = ((state.viewStart - start) * scale).toFloat()
        val width = (state.visibleSeconds * scale).toFloat()
        drawRect(Color.White.copy(alpha = 0.15f), Offset(left, 0f), Size(width, size.height))
        val x = ((state.playhead - start) * scale).toFloat()
        drawLine(Colors.playhead, Offset(x, 0f), Offset(x, size.height), 1f)
    }
}

/** Seconds of the reference. */
@Composable
fun Ruler(state: Annotator, modifier: Modifier = Modifier) {
    val measurer = rememberTextMeasurer()
    Canvas(modifier.fillMaxWidth().height(18.dp).background(Colors.panel).clipToBounds()) {
        val steps = listOf(0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 600.0)
        val step = steps.firstOrNull { it * state.pixelsPerSecond >= 70 } ?: steps.last()
        var tick = ceil(state.viewStart / step).toLong()
        while (state.xOf(tick * step) < size.width) {
            val x = state.xOf(tick * step)
            drawLine(Colors.faint, Offset(x, 0f), Offset(x, size.height), 1f)
            drawText(measurer.measure(clock(tick * step, step), TextStyle(Colors.faint, 10.sp)), topLeft = Offset(x + 3, 1f))
            tick++
        }
    }
}

fun clock(time: Double, step: Double = 0.01): String {
    val decimals = if (step >= 1) 0 else if (step >= 0.1) 1 else 2
    val unit = 10.0.pow(decimals)
    val total = Math.round(abs(time) * unit)
    val perMinute = (60 * unit).toLong()
    val seconds = String.format(java.util.Locale.ROOT, "%0${if (decimals == 0) 2 else decimals + 3}.${decimals}f", total % perMinute / unit)
    return "${if (time < 0 && total > 0) "-" else ""}${total / perMinute}:$seconds"
}
