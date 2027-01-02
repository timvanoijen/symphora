package symphora.desktop.accompanist

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.hoverable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsHoveredAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Popup
import androidx.compose.ui.window.PopupProperties

/** Quiet greys; [accent] is kept for the soloist and for the one thing to do next. */
object Look {
    val background = Color(0xFF161514)
    val surface = Color(0xFF1E1D1B)
    val raised = Color(0xFF2A2826)
    val hover = Color(0xFF35322F)
    val line = Color(0xFF383532)
    val text = Color(0xFFEDE9E3)
    val soft = Color(0xFFA8A29A)
    val accent = Color(0xFFE2B15B)
    val onAccent = Color(0xFF221A0B)
    val orchestra = Color(0xFF9C968D)
    val piano = Color(0xFF7D938F)
    val good = Color(0xFF8CC796)
    val warning = Color(0xFFEE8C80)
    val alarm = Color(0xFFC0392F)
    val confirmed = Color(0xFF3F7D4C)
}

@Composable
fun Words(text: String, modifier: Modifier = Modifier, color: Color = Look.text, size: TextUnit = 13.sp, strong: Boolean = false, lines: Int = 1) {
    val weight = if (strong) FontWeight.SemiBold else FontWeight.Normal
    BasicText(text, modifier, TextStyle(color, size, weight), overflow = TextOverflow.Ellipsis, maxLines = lines)
}

/** Something to click that never takes the keyboard focus, so that the space bar keeps its meaning. */
@Composable
private fun Modifier.press(enabled: Boolean, rest: Color, hover: Color, onClick: () -> Unit): Modifier {
    val source = remember { MutableInteractionSource() }
    val hovered by source.collectIsHoveredAsState()
    return background(if (hovered && enabled) hover else rest)
        .hoverable(source)
        .focusProperties { canFocus = false }
        .clickable(source, null, enabled, onClick = onClick)
}

/** [hint] names the key that does the same. */
@Composable
fun Action(
    text: String, modifier: Modifier = Modifier, icon: (DrawScope.(Color) -> Unit)? = null, hint: String? = null,
    enabled: Boolean = true, primary: Boolean = false, onClick: () -> Unit,
) {
    val color = if (!enabled) Look.soft.copy(alpha = 0.6f) else if (primary) Look.onAccent else Look.text
    val colored = primary && enabled
    Row(
        modifier.clip(CircleShape)
            .press(enabled, if (colored) Look.accent else Look.raised, if (colored) Color(0xFFF0C476) else Look.hover, onClick)
            .height(if (primary) 44.dp else 36.dp).padding(horizontal = if (primary) 24.dp else 16.dp),
        Arrangement.spacedBy(9.dp), Alignment.CenterVertically,
    ) {
        if (icon != null) Canvas(Modifier.size(14.dp)) { icon(color) }
        Words(text, color = color, size = if (primary) 15.sp else 13.sp, strong = primary)
        if (hint != null) Words(hint, color = color.copy(alpha = 0.6f), size = 11.sp)
    }
}

/** As wide as the screen, to hit from the piano without looking for it. */
@Composable
fun BigAction(text: String, explanation: String, modifier: Modifier = Modifier, enabled: Boolean = true, color: Color = Look.alarm, onClick: () -> Unit) {
    Column(
        modifier.fillMaxWidth().height(96.dp).clip(RoundedCornerShape(14.dp))
            .press(enabled, if (enabled) color else Look.raised, color.copy(alpha = 0.85f), onClick),
        Arrangement.Center, Alignment.CenterHorizontally,
    ) {
        Words(text, color = if (enabled) Color.White else Look.soft, size = 22.sp, strong = true)
        Words(explanation, color = if (enabled) Color.White.copy(alpha = 0.85f) else Look.soft)
    }
}

/** A line of text. [onEnd] is called with true on Enter and with false on Escape. */
@Composable
fun TextLine(text: String, hint: String, onFocus: (Boolean) -> Unit, onEnd: (Boolean) -> Unit, onChange: (String) -> Unit) {
    BasicTextField(
        text, onChange,
        Modifier.fillMaxWidth().onFocusChanged { onFocus(it.isFocused) }.onPreviewKeyEvent { event ->
            val enter = event.key == Key.Enter || event.key == Key.NumPadEnter
            val ends = enter || event.key == Key.Escape
            if (ends && event.type == KeyEventType.KeyDown) onEnd(enter)
            ends
        },
        textStyle = TextStyle(Look.text, 16.sp), singleLine = true, cursorBrush = SolidColor(Look.accent),
        decorationBox = { field ->
            Box(Modifier.clip(RoundedCornerShape(8.dp)).background(Look.raised).padding(horizontal = 14.dp, vertical = 12.dp)) {
                if (text.isEmpty()) Words(hint, color = Look.soft, size = 16.sp)
                field()
            }
        },
    )
}

@Composable
fun IconAction(name: String, icon: DrawScope.(Color) -> Unit, modifier: Modifier = Modifier, on: Boolean = false, color: Color = if (on) Look.text else Look.soft, size: Int = 15, onClick: () -> Unit) {
    Box(
        modifier.size(30.dp).clip(RoundedCornerShape(8.dp)).semantics { contentDescription = name }
            .press(true, if (on) Look.hover else Color.Transparent, Look.hover, onClick),
        Alignment.Center,
    ) { Canvas(Modifier.size(size.dp)) { icon(color) } }
}

/** Shows what is chosen; a click opens a list. [content] gets a function that closes it. */
@Composable
fun Dropdown(
    text: String, modifier: Modifier = Modifier, icon: (DrawScope.(Color) -> Unit)? = null, size: TextUnit = 13.sp,
    color: Color = Look.soft, width: Int = 340, atRight: Boolean = false, content: @Composable ColumnScope.(close: () -> Unit) -> Unit,
) {
    var open by remember { mutableStateOf(false) }
    Box(modifier) {
        Row(
            Modifier.clip(RoundedCornerShape(8.dp)).press(true, if (open) Look.hover else Color.Transparent, Look.hover) { open = true }
                .height(36.dp).padding(horizontal = 10.dp),
            Arrangement.spacedBy(8.dp), Alignment.CenterVertically,
        ) {
            if (icon != null) Canvas(Modifier.size(14.dp)) { icon(color) }
            Words(text, Modifier.weight(1f, fill = false), color, size, strong = size > 15.sp)
            Canvas(Modifier.size(9.dp)) { chevron(Look.soft, down = true) }
        }
        if (open) {
            val below = with(LocalDensity.current) { 42.dp.roundToPx() }
            Popup(if (atRight) Alignment.TopEnd else Alignment.TopStart, IntOffset(0, below), { open = false }, PopupProperties(focusable = true)) {
                val shape = RoundedCornerShape(10.dp)
                Column(
                    Modifier.width(width.dp).heightIn(max = 520.dp).clip(shape).background(Look.raised).border(1.dp, Look.line, shape)
                        .verticalScroll(rememberScrollState()).padding(6.dp),
                ) { content { open = false } }
            }
        }
    }
}

@Composable
fun Choice(text: String, chosen: Boolean = false, enabled: Boolean = true, color: Color = Look.text, onClick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(6.dp)).press(enabled, Color.Transparent, Look.line, onClick).padding(horizontal = 10.dp, vertical = 9.dp),
        Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
    ) {
        Canvas(Modifier.size(12.dp)) { if (chosen) check(Look.accent) }
        Words(text, Modifier.weight(1f), if (enabled) color else Look.soft, lines = 2)
    }
}

@Composable
fun Divider(modifier: Modifier = Modifier) = Spacer(modifier.fillMaxWidth().height(1.dp).background(Look.line))

/** Click or drag. [value] goes from 0 to 1. */
@Composable
fun Slider(value: Float, modifier: Modifier = Modifier, color: Color = Look.text, onChange: (Float) -> Unit) {
    val change by rememberUpdatedState(onChange)
    Canvas(
        modifier.height(24.dp).pointerInput(Unit) {
            awaitEachGesture {
                val margin = KNOB.toPx()
                fun move(to: PointerInputChange) {
                    change(((to.position.x - margin) / (size.width - 2 * margin)).coerceIn(0f, 1f))
                    to.consume()
                }
                val down = awaitFirstDown()
                move(down)
                drag(down.id) { move(it) }
            }
        },
    ) {
        val margin = KNOB.toPx()
        val middle = size.height / 2
        val x = margin + value.coerceIn(0f, 1f) * (size.width - 2 * margin)
        drawLine(Look.line, Offset(margin, middle), Offset(size.width - margin, middle), 3.dp.toPx(), StrokeCap.Round)
        drawLine(color, Offset(margin, middle), Offset(x, middle), 3.dp.toPx(), StrokeCap.Round)
        drawCircle(color, margin, Offset(x, middle))
    }
}

private val KNOB = 6.dp

@Composable
fun Switch(name: String, on: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(6.dp)).press(true, Color.Transparent, Look.hover) { onChange(!on) }.padding(vertical = 6.dp),
        Arrangement.spacedBy(10.dp), Alignment.CenterVertically,
    ) {
        Words(name, Modifier.weight(1f))
        Canvas(Modifier.width(32.dp).height(18.dp)) {
            drawRoundRect(if (on) Look.accent else Look.line, cornerRadius = CornerRadius(size.height / 2))
            drawCircle(if (on) Look.onAccent else Look.soft, size.height * 0.34f, Offset(if (on) size.width - size.height / 2 else size.height / 2, size.height / 2))
        }
    }
}

// Icons, drawn to fill the canvas.

private fun DrawScope.shape(color: Color, vararg points: Pair<Float, Float>, filled: Boolean = true) {
    val path = Path()
    points.forEachIndexed { i, (x, y) -> if (i == 0) path.moveTo(x * size.width, y * size.height) else path.lineTo(x * size.width, y * size.height) }
    if (filled) drawPath(path.apply { close() }, color) else drawPath(path, color, style = Stroke(1.6.dp.toPx(), cap = StrokeCap.Round))
}

private fun DrawScope.stroke(color: Color, x1: Float, y1: Float, x2: Float, y2: Float) =
    drawLine(color, Offset(x1 * size.width, y1 * size.height), Offset(x2 * size.width, y2 * size.height), 1.6.dp.toPx(), StrokeCap.Round)

private fun DrawScope.arc(color: Color, from: Float, sweep: Float, x: Float, y: Float, width: Float, height: Float) =
    drawArc(color, from, sweep, false, Offset(x * size.width, y * size.height), Size(width * size.width, height * size.height), style = Stroke(1.6.dp.toPx(), cap = StrokeCap.Round))

fun DrawScope.play(color: Color) = shape(color, 0.15f to 0f, 1f to 0.5f, 0.15f to 1f)
fun DrawScope.stop(color: Color) = drawRoundRect(color, Offset(size.width * 0.08f, size.height * 0.08f), size * 0.84f, CornerRadius(2.dp.toPx()))
fun DrawScope.check(color: Color) = shape(color, 0.05f to 0.55f, 0.38f to 0.88f, 0.95f to 0.15f, filled = false)
fun DrawScope.plus(color: Color) { minus(color); stroke(color, 0.5f, 0.1f, 0.5f, 0.9f) }
fun DrawScope.minus(color: Color) = stroke(color, 0.1f, 0.5f, 0.9f, 0.5f)

fun DrawScope.chevron(color: Color, down: Boolean) =
    if (down) shape(color, 0f to 0.25f, 0.5f to 0.75f, 1f to 0.25f, filled = false) else shape(color, 0.25f to 0f, 0.75f to 0.5f, 0.25f to 1f, filled = false)

fun DrawScope.whole(color: Color) {
    stroke(color, 0f, 0.1f, 0f, 0.9f)
    stroke(color, 1f, 0.1f, 1f, 0.9f)
    stroke(color, 0.22f, 0.5f, 0.78f, 0.5f)
    shape(color, 0.38f to 0.3f, 0.2f to 0.5f, 0.38f to 0.7f, filled = false)
    shape(color, 0.62f to 0.3f, 0.8f to 0.5f, 0.62f to 0.7f, filled = false)
}

fun DrawScope.speaker(color: Color, on: Boolean) {
    shape(color, 0f to 0.33f, 0.22f to 0.33f, 0.52f to 0.05f, 0.52f to 0.95f, 0.22f to 0.67f, 0f to 0.67f)
    if (on) {
        arc(color, -50f, 100f, 0.4f, 0.3f, 0.35f, 0.4f)
        arc(color, -50f, 100f, 0.35f, 0.08f, 0.65f, 0.84f)
    } else {
        stroke(color, 0.7f, 0.35f, 1f, 0.65f)
        stroke(color, 1f, 0.35f, 0.7f, 0.65f)
    }
}

fun DrawScope.microphone(color: Color) {
    drawRoundRect(color, Offset(size.width * 0.34f, 0f), Size(size.width * 0.32f, size.height * 0.58f), CornerRadius(size.width * 0.16f))
    arc(color, 0f, 180f, 0.16f, 0.1f, 0.68f, 0.66f)
    stroke(color, 0.5f, 0.78f, 0.5f, 1f)
}

fun DrawScope.headphones(color: Color) {
    arc(color, 180f, 180f, 0.06f, 0.05f, 0.88f, 1f)
    for (x in listOf(0f, 0.74f)) drawRoundRect(color, Offset(size.width * x, size.height * 0.55f), Size(size.width * 0.26f, size.height * 0.42f), CornerRadius(2.dp.toPx()))
}

fun DrawScope.settings(color: Color) {
    for ((y, knob) in listOf(0.15f to 0.7f, 0.5f to 0.3f, 0.85f to 0.6f)) {
        stroke(color, 0f, y, 1f, y)
        drawCircle(color, size.width * 0.14f, Offset(size.width * knob, size.height * y))
    }
}
