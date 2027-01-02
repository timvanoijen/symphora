package symphora.desktop.accompanist

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEvent
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerEventType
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
import kotlinx.coroutines.delay
import symphora.desktop.clock
import symphora.desktop.drawWave

private val HEADER = 190.dp
private val FOLDED = 44.dp

/** The names are those of folders. */
private fun title(name: String) = name.replace('-', ' ').replaceFirstChar { it.uppercase() }

/** From top to bottom: what is played and on what, how it is going, the sound, and what to do. */
@Composable
fun AccompanistScreen(state: Accompanist, chooseConcert: () -> Unit, chooseSolo: () -> Unit) {
    LaunchedEffect(state.isPlaying, state.isAccompanying) {
        while (state.isPlaying || state.isAccompanying) {
            withFrameNanos { }
            state.tick()
        }
    }
    var showSettings by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().background(Look.background)) {
        TopBar(state, chooseConcert, chooseSolo, showSettings) { showSettings = !showSettings }
        Row(Modifier.weight(1f)) {
            Column(Modifier.weight(1f).fillMaxHeight().padding(horizontal = 16.dp)) {
                Situation(state)
                if (state.orchestra == null) Empty(state, chooseConcert, Modifier.weight(1f)) else Lanes(state, showSettings, Modifier.weight(1f))
            }
            if (showSettings) SettingsPanel(state) { showSettings = false }
        }
        if (state.explaining != null) Explanation(state)
        if (state.orchestra != null && state.reporting) ReportButton(state)
        if (state.orchestra != null) Transport(state)
    }
}

/** Room to write what was strange. It goes away by itself, sooner when it is not touched. */
@Composable
private fun Explanation(state: Accompanist) {
    val touched = state.isTyping || state.note.isNotEmpty()
    LaunchedEffect(state.explaining, touched, state.note) {
        delay(if (touched) 30_000 else 10_000)
        state.finishNote()
    }
    Row(
        Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, bottom = 12.dp).clip(RoundedCornerShape(14.dp)).background(Look.surface).padding(12.dp),
        Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
    ) {
        Box(Modifier.weight(1f)) {
            TextLine(state.note, "What was strange at ${clock(state.explaining?.time ?: 0.0, 1.0)}? (optional)", { state.isTyping = it }, { state.finishNote(it) }) { state.note = it }
        }
        if (touched) Action("Save", hint = "Enter") { state.finishNote() }
        else Action("No explanation") { state.finishNote(keep = false) }
    }
}

/** For a while it tells that the report has been stored; it can be pressed again meanwhile. */
@Composable
private fun ReportButton(state: Accompanist) {
    val report = state.report
    var fresh by remember { mutableStateOf(false) }
    LaunchedEffect(report) {
        fresh = report != null
        delay(4000)
        fresh = false
    }
    val (text, explanation) = when {
        !state.canReport -> "Report strange behaviour" to "Available once you have played with the orchestra"
        report != null && fresh && report.stored -> "Stored, thank you" to "At ${clock(report.time, 1.0)}. Just play on, or press again for something else."
        report != null && fresh -> "This could not be stored" to "The session is not being recorded. Is the disk full?"
        else -> "Report strange behaviour" to if (state.isAccompanying) "Press when it happens, and just play on" else "About what you played last"
    }
    val stored = report != null && fresh && report.stored
    BigAction(text, explanation, Modifier.padding(start = 16.dp, end = 16.dp, bottom = 12.dp), state.canReport, if (stored) Look.confirmed else Look.alarm) { state.report() }
}

@Composable
private fun TopBar(state: Accompanist, chooseConcert: () -> Unit, chooseSolo: () -> Unit, showSettings: Boolean, toggleSettings: () -> Unit) {
    Row(Modifier.fillMaxWidth().background(Look.surface).padding(horizontal = 10.dp, vertical = 8.dp), Arrangement.spacedBy(6.dp), Alignment.CenterVertically) {
        Box(Modifier.weight(1f)) {
            Dropdown(state.concert?.let(::title) ?: "Choose a piece", size = 17.sp, color = Look.text, width = 460) { close ->
                for (name in state.concerts) Choice(title(name), name == state.concert, !state.isSeparating) { close(); state.open(name) }
                if (state.concerts.isNotEmpty()) Divider(Modifier.padding(vertical = 6.dp))
                Choice("Add a recording with orchestra…", enabled = !state.isSeparating) { close(); chooseConcert() }
            }
        }
        val recorded = state.input is SoloInput.Recording
        Dropdown(
            state.input?.name ?: "No microphone", Modifier.widthIn(max = 260.dp), { if (recorded) play(it) else microphone(it) },
            color = if (state.input == null) Look.warning else Look.soft, atRight = true,
        ) { close ->
            Heading("The soloist")
            for (input in state.inputs) Choice(input.name, input === state.input) { close(); state.choose(input) }
            Divider(Modifier.padding(vertical = 6.dp))
            Choice("Use a recording of a pianist…") { close(); chooseSolo() }
            Choice("Look for devices again") { state.findDevices() }
        }
        Dropdown(
            state.output.name, Modifier.widthIn(max = 260.dp), { headphones(it) },
            color = if (state.missingOutput == null) Look.soft else Look.warning, atRight = true,
        ) { close ->
            Heading("Play sound on")
            state.missingOutput?.let { Words("Not connected: $it. Connect it and look again.", Modifier.padding(10.dp), Look.warning, 12.sp, lines = 4) }
            for (output in state.outputs) Choice(output.name, output === state.output) { close(); state.choose(output) }
            Divider(Modifier.padding(vertical = 6.dp))
            Choice("Look for devices again") { state.findDevices() }
        }
        IconAction("Settings", { settings(it) }, Modifier.padding(horizontal = 6.dp), showSettings, onClick = toggleSettings)
    }
}

@Composable
private fun Heading(text: String) = Words(text, Modifier.padding(start = 10.dp, top = 6.dp, bottom = 4.dp), Look.soft, 12.sp)

/** One line, large enough to read from the piano: how it is going, or what to do next. */
@Composable
private fun Situation(state: Accompanist) {
    val decision = state.decision
    val problem = state.message
    val busy = state.busy
    val (text, color) = when {
        problem != null -> problem to Look.warning
        busy != null -> busy.first + (busy.second?.let { ": ${(it * 100).roundToInt()}%" } ?: "…") to Look.soft
        decision != null -> when (decision.state) {
            "leading" -> "The orchestra leads" to Look.text
            // Only now, as the orchestra may be heard faintly in the headphones while it plays.
            "waiting" if decision.faint -> "I hear you, but too softly: turn up the microphone" to Look.warning
            "waiting" -> "The orchestra waits for you" to Look.accent
            else -> "The orchestra follows you" to Look.good
        }
        state.orchestra == null -> "" to Look.soft
        state.isPlaying -> "Listening to the recording" to Look.soft
        state.accompanyObstacle != null -> state.accompanyObstacle + "…" to Look.soft
        else -> "Ready when you are" to Look.text
    }
    Column {
        Row(Modifier.fillMaxWidth().height(64.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
            if (decision != null && problem == null && busy == null) Canvas(Modifier.size(10.dp)) { drawCircle(color) }
            Words(text, Modifier.weight(1f), color, if (problem == null) 22.sp else 15.sp, lines = if (problem == null) 1 else 3)
            if (decision != null) {
                Figure("Speed", "${(decision.speed * 100).roundToInt()}%")
                Figure("You", "${decision.level.roundToInt()} dB")
            } else if (problem == null && busy == null && state.orchestra != null && !state.isPlaying && state.input is SoloInput.Device) {
                Words("Wear headphones: the microphone must not hear the orchestra.", color = Look.soft)
            }
        }
        val share = busy?.second
        Canvas(Modifier.fillMaxWidth().height(3.dp)) {
            if (share != null) {
                drawRect(Look.line)
                drawRect(Look.accent, size = Size(size.width * share.toFloat(), size.height))
            }
        }
    }
}

@Composable
private fun Figure(name: String, value: String) = Column(Modifier.width(64.dp), horizontalAlignment = Alignment.End) {
    Words(value, size = 16.sp)
    Words(name, color = Look.soft, size = 11.sp)
}

@Composable
private fun Empty(state: Accompanist, chooseConcert: () -> Unit, modifier: Modifier) {
    Column(modifier.fillMaxWidth(), Arrangement.spacedBy(16.dp, Alignment.CenterVertically), Alignment.CenterHorizontally) {
        val name = state.concert
        when {
            state.isSeparating -> {
                Words("Separating the piano from the orchestra", size = 20.sp)
                Words("This is needed only once, but takes several times as long as the recording. You can stop, and go on later.", color = Look.soft, lines = 2)
                Action("Stop for now", icon = { stop(it) }) { state.stopSeparating() }
            }
            state.busy != null -> Unit
            name != null && !state.files.isSeparated(name) -> {
                Words("This recording has not been completely separated yet", size = 20.sp)
                Action("Go on separating", primary = true) { state.continueSeparating() }
            }
            else -> {
                Words("What do you want to play?", size = 20.sp)
                if (state.concerts.isEmpty()) Words("Add a recording of a piece for piano and orchestra.", color = Look.soft)
                else Column(Modifier.width(520.dp).weight(1f, fill = false).clip(RoundedCornerShape(10.dp)).background(Look.surface).verticalScroll(rememberScrollState()).padding(6.dp)) {
                    for (concert in state.concerts) Choice(title(concert)) { state.open(concert) }
                }
                Action("Add a recording…", icon = { plus(it) }, primary = state.concerts.isEmpty(), onClick = chooseConcert)
            }
        }
    }
}

/** What to do: one thing stands out. */
@Composable
private fun Transport(state: Accompanist) {
    Row(Modifier.fillMaxWidth().height(76.dp).background(Look.surface).padding(horizontal = 20.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
        Row(Modifier.weight(1f), Arrangement.spacedBy(8.dp), Alignment.Bottom) {
            Words(clock(state.playhead, 0.1), size = 20.sp)
            Words("of ${clock(state.duration, 1.0)}", Modifier.padding(bottom = 2.dp), Look.soft)
        }
        if (state.isAccompanying) {
            // Stop takes the place of the button that started it, so that a double click does no harm.
            Action("Orchestra in!", hint = "C") { state.cue() }
            Action("Stop", icon = { stop(it) }, hint = "Enter", primary = true) { state.stop() }
        } else {
            if (state.isPlaying) Action("Stop", icon = { stop(it) }, hint = "Space") { state.togglePlay() }
            else Action("Listen", icon = { play(it) }, hint = "Space") { state.togglePlay() }
            Action("Accompany me", hint = "Enter", enabled = state.accompanyObstacle == null, primary = true) { state.accompany() }
        }
        Box(Modifier.weight(1f), Alignment.CenterEnd) {
            if (!state.isPlaying && !state.isAccompanying) Words("Click in a track to choose where to start", color = Look.soft, size = 12.sp)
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

@Composable
private fun Lanes(state: Accompanist, showThreshold: Boolean, modifier: Modifier) {
    Column(modifier.padding(bottom = 16.dp), Arrangement.spacedBy(6.dp)) {
        Row(Modifier.height(30.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.width(HEADER)) {
                IconAction("Zoom out", { minus(it) }) { state.zoom(1 / 1.5) }
                IconAction("Zoom in", { plus(it) }) { state.zoom(1.5) }
                IconAction("Show the whole recording", { whole(it) }) { state.zoom(0.0001) }
            }
            Ruler(state, Modifier.weight(1f).fillMaxHeight())
        }
        Lane(state, Part.ORCHESTRA, "Orchestra", 1f) { Recorded(state, Part.ORCHESTRA) }
        Lane(state, Part.PIANO, "Piano in the recording", 1f) { Recorded(state, Part.PIANO) }
        // What a microphone hears is not played back: it would come too late.
        Lane(state, Part.SOLOIST, "You", 0.7f, state.input is SoloInput.Recording) { Soloist(state, showThreshold) }
    }
}

/** A sound with its controls on the left. It can be folded, to make room for the others. */
@Composable
private fun ColumnScope.Lane(state: Accompanist, part: Part, name: String, weight: Float, hasSound: Boolean = true, sound: @Composable () -> Unit) {
    var folded by remember { mutableStateOf(false) }
    val audible = hasSound && state.isHeard(part)
    Row((if (folded) Modifier.height(FOLDED) else Modifier.weight(weight)).fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Look.surface)) {
        Column(Modifier.width(HEADER).fillMaxHeight().padding(horizontal = 8.dp, vertical = 7.dp)) {
            Row(Modifier.height(30.dp), Arrangement.spacedBy(4.dp), Alignment.CenterVertically) {
                IconAction(if (folded) "Unfold $name" else "Fold $name", { chevron(it, down = !folded) }, Modifier.size(22.dp), size = 9) { folded = !folded }
                Words(name, Modifier.weight(1f), if (audible || !hasSound) Look.text else Look.soft, strong = true)
                if (folded && hasSound) Mute(state, part, name, audible)
            }
            if (!folded && hasSound) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Mute(state, part, name, audible)
                    Slider(state.volumeOf(part), Modifier.weight(1f), if (audible) Look.text else Look.soft) { state.changeVolume(part, it) }
                    Words(if (audible) "${(state.volumeOf(part) * 100).roundToInt()}%" else "off", Modifier.width(34.dp), Look.soft, 11.sp)
                }
            }
        }
        Box(Modifier.weight(1f).fillMaxHeight().clipToBounds().navigation(state)) {
            sound()
            Canvas(Modifier.fillMaxSize()) { drawPositions(state, dim = part != Part.SOLOIST) }
        }
    }
}

@Composable
private fun Mute(state: Accompanist, part: Part, name: String, audible: Boolean) =
    IconAction(if (audible) "Turn off $name" else "Turn on $name", { speaker(it, audible) }, color = if (audible) Look.text else Look.soft) { state.toggleHeard(part) }

private fun DrawScope.drawPositions(state: Accompanist, dim: Boolean) {
    val start = state.xOf(state.start)
    val now = state.xOf(state.playhead)
    // What has been played steps back.
    if (dim && now > start) drawRect(Look.surface.copy(alpha = 0.5f), Offset(start, 0f), Size(now - start, size.height))
    drawLine(Look.soft, Offset(start, 0f), Offset(start, size.height), 1f)
    drawLine(Look.text, Offset(now, 0f), Offset(now, size.height), 2.dp.toPx())
}

@Composable
private fun Recorded(state: Accompanist, part: Part) {
    val clip = if (part == Part.ORCHESTRA) state.orchestra else state.piano
    val color = if (part == Part.ORCHESTRA) Look.orchestra else Look.piano
    val audible = state.isHeard(part)
    Canvas(Modifier.fillMaxSize()) {
        // Where the piano rests, the orchestra leads.
        for (rest in state.rests) {
            val from = state.xOf(rest.start)
            drawRect(Look.hover, Offset(from, 0f), Size(state.xOf(rest.endInclusive) - from, size.height))
        }
        clip?.let { drawWave(it, if (audible) color else color.copy(alpha = 0.35f)) { x -> state.viewStart + x / state.pixelsPerSecond } }
    }
}

/** How loud the soloist played, at the place in the recording where the tracker heard it. */
@Composable
private fun Soloist(state: Accompanist, showThreshold: Boolean) {
    Canvas(Modifier.fillMaxSize()) {
        (state.input as? SoloInput.Recording)?.let { recording ->
            val played = state.soloist.lastOrNull()?.time ?: Double.NEGATIVE_INFINITY
            drawWave(recording.clip, Look.accent.copy(alpha = 0.45f)) { x ->
                val time = state.viewStart + x / state.pixelsPerSecond
                // Before that, the bars below show what was played where.
                if (time < played) -1.0 else state.soloTime(time)
            }
        }
        for (moment in state.soloist) {
            val x = state.xOf(moment.time)
            if (x < 0 || x > size.width) continue
            val height = moment.level * size.height * 0.9f
            drawRect(Look.accent, Offset(x, size.height - height), Size(maxOf(1f, (state.pixelsPerSecond / 20).toFloat()), height))
        }
        if (showThreshold && !state.automatic) {
            val quiet = size.height * (1 - 0.9f * ((state.threshold + 60) / 60).toFloat().coerceIn(0f, 1f))
            drawLine(Look.warning, Offset(0f, quiet), Offset(size.width, quiet), 1f)
        }
    }
}

@Composable
private fun Ruler(state: Accompanist, modifier: Modifier) {
    val measurer = rememberTextMeasurer()
    Canvas(modifier.clipToBounds().navigation(state)) {
        val steps = listOf(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0)
        val step = steps.firstOrNull { it * state.pixelsPerSecond >= 70 } ?: steps.last()
        var tick = ceil(state.viewStart / step).toLong()
        while (state.xOf(tick * step) < size.width) {
            val x = state.xOf(tick * step)
            drawLine(Look.line, Offset(x, size.height - 6.dp.toPx()), Offset(x, size.height), 1f)
            drawText(measurer.measure(clock(tick * step, step), TextStyle(Look.soft, 11.sp)), topLeft = Offset(x + 4, 6.dp.toPx()))
            tick++
        }
        // A flag where playing starts.
        val start = state.xOf(state.start)
        val side = 7.dp.toPx()
        drawPath(Path().apply { moveTo(start, size.height - side); lineTo(start + side, size.height - side); lineTo(start, size.height); close() }, Look.accent)
    }
}

fun shortcut(state: Accompanist, event: KeyEvent): Boolean {
    if (state.isTyping || event.type != KeyEventType.KeyDown) return false
    when (event.key) {
        Key.Spacebar -> state.togglePlay()
        Key.Enter -> if (state.isAccompanying) state.stop() else state.accompany()
        Key.C -> state.cue()
        Key.R -> state.report()
        Key.MoveHome -> state.startAt(0.0)
        Key.F -> state.zoom(0.0001)
        else -> return false
    }
    return true
}
