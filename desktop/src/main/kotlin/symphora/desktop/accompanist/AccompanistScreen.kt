package symphora.desktop.accompanist

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEvent
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.isShiftPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.pow
import kotlin.math.roundToInt
import symphora.desktop.Button
import symphora.desktop.Colors
import symphora.desktop.Label
import symphora.desktop.audio.Clip
import symphora.desktop.clock
import symphora.desktop.drawWave

private val rest = Color(0x33FFFFFF)
private val KNOB = 7.dp

@Composable
fun AccompanistScreen(state: Accompanist, chooseConcert: () -> Unit, chooseSolo: () -> Unit) {
    LaunchedEffect(state.isPlaying, state.isAccompanying) {
        while (state.isPlaying || state.isAccompanying) {
            withFrameNanos { }
            state.tick()
        }
    }
    Row(Modifier.fillMaxSize().background(Colors.background)) {
        Sidebar(state, chooseConcert, chooseSolo)
        Column(Modifier.fillMaxSize().padding(12.dp), Arrangement.spacedBy(8.dp)) {
            Status(state)
            if (state.orchestra == null) {
                Empty(state, chooseConcert, Modifier.weight(1f))
            } else {
                Ruler(state)
                Lane(state, Part.ORCHESTRA, "Orchestra", state.orchestra, Colors.referenceWave, state.hearing.orchestra, Modifier.weight(1f))
                Lane(state, Part.PIANO, "Piano in the recording", state.piano, Colors.trackWave, state.hearing.piano, Modifier.weight(1f))
                SoloistLane(state, Modifier.weight(0.6f))
                Controls(state)
            }
        }
    }
}

@Composable
private fun Sidebar(state: Accompanist, chooseConcert: () -> Unit, chooseSolo: () -> Unit) {
    Column(
        Modifier.width(260.dp).fillMaxHeight().background(Colors.panel).padding(12.dp).verticalScroll(rememberScrollState()),
        Arrangement.spacedBy(6.dp),
    ) {
        Label("RECORDINGS WITH ORCHESTRA", color = Colors.faint, size = 11.sp)
        for (name in state.concerts) {
            Button(name, chosen = name == state.concert, enabled = !state.isSeparating, modifier = Modifier.fillMaxWidth()) { state.open(name) }
        }
        Button("Add a recording…", enabled = !state.isSeparating, onClick = chooseConcert)
        Spacer(Modifier.height(16.dp))
        Label("THE SOLOIST", color = Colors.faint, size = 11.sp)
        for (input in state.inputs) {
            Button(input.name, chosen = input === state.input, modifier = Modifier.fillMaxWidth()) { state.choose(input) }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Button("Use a recording…", onClick = chooseSolo)
            Button("Refresh") { state.findDevices() }
        }
        Spacer(Modifier.height(16.dp))
        Label("PLAY SOUND ON", color = Colors.faint, size = 11.sp)
        for (output in state.outputs) {
            Button(output.name, chosen = output === state.output, modifier = Modifier.fillMaxWidth()) { state.choose(output) }
        }
        state.missingOutput?.let {
            Label("Not connected: $it.", color = Colors.selected, size = 11.sp)
            Label("Connect it and press Refresh.", color = Colors.selected, size = 11.sp)
        }
        Spacer(Modifier.height(16.dp))
        Setting("Silence below", "${state.threshold.roundToInt()} dB", { state.changeThreshold(state.threshold - 2) }, { state.changeThreshold(state.threshold + 2) })
        Label("Sound softer than this is ignored. It must be above", color = Colors.faint, size = 11.sp)
        Label("the noise of the room and below soft playing.", color = Colors.faint, size = 11.sp)
        Spacer(Modifier.height(6.dp))
        Setting("Input delay", "${state.delay} ms", { state.changeDelay(state.delay - 10) }, { state.changeDelay(state.delay + 10) })
        Label("Raise it if the orchestra is always late.", color = Colors.faint, size = 11.sp)
        Label("Not used for a recording.", color = Colors.faint, size = 11.sp)
        Spacer(Modifier.height(6.dp))
        Button("Tune the orchestra to the soloist", chosen = state.inTune) { state.inTune = !state.inTune }
        val cents = state.decision?.tuning?.roundToInt()
        Label(if (cents == null || !state.inTune) "With a microphone, after some seconds of playing." else "Now ${if (cents > 0) "+" else ""}$cents hundredths of a semitone.", color = Colors.faint, size = 11.sp)
        Spacer(Modifier.height(6.dp))
        Label("Use headphones with a microphone: it must not", color = Colors.referenceText, size = 11.sp)
        Label("hear the orchestra.", color = Colors.referenceText, size = 11.sp)
    }
}

@Composable
private fun Setting(name: String, value: String, less: () -> Unit, more: () -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Label(name, Modifier.width(100.dp))
        Button("−", onClick = less)
        Label(value, Modifier.width(56.dp))
        Button("+", onClick = more)
    }
}

@Composable
private fun Status(state: Accompanist) {
    Row(Modifier.height(24.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Label(state.concert ?: "Symphora", size = 16.sp)
        state.busy?.let { (what, share) ->
            Label(if (share == null) "$what…" else "$what: ${(share * 100).roundToInt()}%", color = Colors.faint)
        }
        state.message?.let { Label(it, color = Colors.selected) }
    }
}

@Composable
private fun Empty(state: Accompanist, chooseConcert: () -> Unit, modifier: Modifier) {
    Column(modifier.fillMaxWidth(), Arrangement.spacedBy(10.dp, Alignment.CenterVertically), Alignment.CenterHorizontally) {
        val name = state.concert
        when {
            state.isSeparating -> {
                Label("The piano is being separated from the orchestra. This is needed only once, but takes")
                Label("several times as long as the recording. You can stop, and go on later.")
                Button("Stop for now") { state.stopSeparating() }
            }
            state.busy != null -> Unit
            name != null && !state.files.isSeparated(name) -> {
                Label("This recording has not been completely separated yet.")
                Button("Go on separating") { state.continueSeparating() }
            }
            else -> {
                Label("Choose a recording of a piece for piano and orchestra on the left, or add one.")
                Button("Add a recording…", onClick = chooseConcert)
            }
        }
    }
}

@Composable
private fun Controls(state: Accompanist) {
    Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
        val running = state.isPlaying || state.isAccompanying
        Button(if (running) "Stop" else "Listen", chosen = state.isPlaying) { state.togglePlay() }
        Button("Accompany me", chosen = state.isAccompanying, enabled = state.accompanyObstacle == null) { state.accompany() }
        if (state.isAccompanying) Button("Orchestra in! (C)") { state.cue() }
        Label(clock(state.playhead, 0.1), Modifier.width(60.dp))
        Label("Hear", color = Colors.faint)
        for (hearing in Hearing.entries) if (hearing != Hearing.SOLOIST || state.input is SoloInput.Recording) Button(hearing.label, chosen = state.hearing == hearing) { state.hearing = hearing }
        if (state.input is SoloInput.Recording) Button("+ Soloist", chosen = state.hearSoloist) { state.hearSoloist = !state.hearSoloist }
        Spacer(Modifier.width(8.dp))
        val decision = state.decision
        if (decision != null) {
            val (text, color) = when (decision.state) {
                "leading" -> "The orchestra leads" to Colors.referenceText
                "waiting" -> "The orchestra waits for you" to Colors.selected
                else -> "The orchestra follows you" to Colors.doneText
            }
            Label(text, color = color, size = 16.sp)
            Label("speed ${(decision.speed * 100).roundToInt()}%   sound ${decision.level.roundToInt()} dB", color = Colors.faint)
        } else {
            val solo = state.input is SoloInput.Recording
            Label(
                state.accompanyObstacle ?: if (state.isPlaying) "" else if (solo) "Now press “Accompany me”" else "Click in a waveform to choose where to start",
                color = Colors.referenceText,
            )
        }
    }
}

private fun Accompanist.xOf(time: Double) = ((time - viewStart) * pixelsPerSecond).toFloat()

/** Click chooses the starting point; the wheel zooms, and moves with Shift. */
private fun Modifier.navigation(state: Accompanist) = this
    .onSizeChanged { state.resize(it.width) }
    .pointerInput(state) { detectTapGestures { state.startAt(state.viewStart + it.x / state.pixelsPerSecond) } }
    .pointerInput(state) {
        awaitPointerEventScope {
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
    }

private fun DrawScope.drawPositions(state: Accompanist) {
    val start = state.xOf(state.start)
    drawLine(Colors.mark, Offset(start, 0f), Offset(start, size.height), 1f)
    val now = state.xOf(state.playhead)
    drawLine(Colors.playhead, Offset(now, 0f), Offset(now, size.height), 1.5f)
}

@Composable
private fun Lane(state: Accompanist, part: Part, name: String, clip: Clip?, color: Color, audible: Boolean, modifier: Modifier) {
    Box(modifier.fillMaxWidth().background(Colors.panel).clipToBounds().navigation(state)) {
        Canvas(Modifier.fillMaxSize()) {
            // Where the piano rests, the orchestra leads.
            for (part in state.rests) {
                val from = state.xOf(part.start)
                drawRect(rest, Offset(from, 0f), Size(state.xOf(part.endInclusive) - from, size.height))
            }
            clip?.let { drawWave(it, if (audible) color else color.copy(alpha = 0.4f)) { x -> state.viewStart + x / state.pixelsPerSecond } }
        }
        Canvas(Modifier.fillMaxSize()) { drawPositions(state) }
        Label(name, Modifier.padding(6.dp), color = if (audible) Colors.text else Colors.faint)
        Volume(state, part, audible, Modifier.align(Alignment.TopEnd))
    }
}

/** Click or drag to change how loud a part is. */
@Composable
private fun Volume(state: Accompanist, part: Part, audible: Boolean, modifier: Modifier) {
    val color = if (audible) Colors.text else Colors.faint
    Row(modifier.background(Colors.panel.copy(alpha = 0.8f)).padding(horizontal = 6.dp), Arrangement.spacedBy(6.dp), Alignment.CenterVertically) {
        Label("Volume", color = color)
        Canvas(
            Modifier.width(120.dp).height(28.dp).pointerInput(state, part) {
                awaitEachGesture {
                    val margin = KNOB.toPx()
                    fun move(change: PointerInputChange) {
                        state.changeVolume(part, (change.position.x - margin) / (size.width - 2 * margin))
                        change.consume()
                    }
                    val down = awaitFirstDown()
                    move(down)
                    drag(down.id) { move(it) }
                }
            },
        ) {
            val margin = KNOB.toPx()
            val middle = size.height / 2
            val x = margin + state.volumeOf(part) * (size.width - 2 * margin)
            drawLine(Colors.faint, Offset(margin, middle), Offset(size.width - margin, middle), 3.dp.toPx())
            drawLine(color, Offset(margin, middle), Offset(x, middle), 3.dp.toPx())
            drawCircle(color, margin, Offset(x, middle))
        }
        Label(if (audible) "${(state.volumeOf(part) * 100).roundToInt()}%" else "off", Modifier.width(40.dp), color = color)
    }
}

/** How loud the soloist played, at the place in the recording where the tracker heard it. */
@Composable
private fun SoloistLane(state: Accompanist, modifier: Modifier) {
    Box(modifier.fillMaxWidth().background(Colors.panel).clipToBounds().navigation(state)) {
        Canvas(Modifier.fillMaxSize()) {
            (state.input as? SoloInput.Recording)?.let { recording ->
                val played = state.soloist.lastOrNull()?.time ?: Double.NEGATIVE_INFINITY
                drawWave(recording.clip, Colors.playhead.copy(alpha = 0.35f)) { x ->
                    val time = state.viewStart + x / state.pixelsPerSecond
                    // Before that, the bars below show what was played where.
                    if (time < played) -1.0 else state.soloTime(time)
                }
            }
            for (part in state.soloist) {
                val x = state.xOf(part.time)
                if (x < 0 || x > size.width) continue
                val height = part.level * size.height * 0.9f
                drawRect(Colors.playhead.copy(alpha = 0.6f), Offset(x, size.height - height), Size(maxOf(1f, (state.pixelsPerSecond / 20).toFloat()), height))
            }
            val quiet = size.height * (1 - 0.9f * ((state.threshold + 60) / 60).toFloat().coerceIn(0f, 1f))
            drawLine(Colors.selected.copy(alpha = 0.6f), Offset(0f, quiet), Offset(size.width, quiet), 1f)
        }
        Canvas(Modifier.fillMaxSize()) { drawPositions(state) }
        Label("You" + (state.input?.let { " (${it.name})" } ?: ""), Modifier.padding(6.dp))
        // What a microphone hears is not played back: it would come too late.
        if (state.input is SoloInput.Recording) {
            val audible = if (state.isPlaying) state.hearing == Hearing.SOLOIST else state.hearSoloist
            Volume(state, Part.SOLOIST, audible, Modifier.align(Alignment.TopEnd))
        }
    }
}

@Composable
private fun Ruler(state: Accompanist) {
    val measurer = rememberTextMeasurer()
    Canvas(Modifier.fillMaxWidth().height(18.dp).background(Colors.panel).clipToBounds()) {
        val steps = listOf(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0)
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

fun shortcut(state: Accompanist, event: KeyEvent): Boolean {
    if (event.type != KeyEventType.KeyDown) return false
    when (event.key) {
        Key.Spacebar -> state.togglePlay()
        Key.Enter -> if (state.isAccompanying) state.stop() else state.accompany()
        Key.C -> state.cue()
        Key.MoveHome -> state.startAt(0.0)
        Key.F -> state.zoom(0.0001)
        else -> return false
    }
    return true
}
