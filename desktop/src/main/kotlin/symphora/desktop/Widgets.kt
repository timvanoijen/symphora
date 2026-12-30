package symphora.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.input.TextFieldLineLimits
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.foundation.text.input.clearText
import androidx.compose.foundation.text.input.setTextAndPlaceCursorAtEnd
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

object Colors {
    val background = Color(0xFF17191D)
    val panel = Color(0xFF20242A)
    val button = Color(0xFF2E343D)
    val chosen = Color(0xFF3D6FB6)
    val text = Color(0xFFE4E7EB)
    val faint = Color(0xFF98A2AE)
    val referenceWave = Color(0xFF6FA8DC)
    val trackWave = Color(0xFFE0A458)
    val mark = Color(0xFFF2F4F7)
    val doubtful = Color(0xFFC58BFF)
    val selected = Color(0xFFFF6B8A)
    val playhead = Color(0xFF7CE38B)
    val editing = Color(0xFF8DB9F2)
    val done = Color(0xFF2E7D46)
    val doneText = Color(0xFF7CE38B)
    val reference = Color(0xFF8A6A1F)
    val referenceText = Color(0xFFF2C14E)
    val unmatched = Color(0xFFFF6A3D)
    val loop = Color(0x337CE38B)
}

@Composable
fun Label(text: String, modifier: Modifier = Modifier, color: Color = Colors.text, size: TextUnit = 13.sp, lines: Int = 1) {
    BasicText(text, modifier, TextStyle(color, size), overflow = TextOverflow.Ellipsis, maxLines = lines)
}

/** Never takes the keyboard focus, so that the space bar keeps meaning play and pause. */
@Composable
fun Button(text: String, chosen: Boolean = false, enabled: Boolean = true, modifier: Modifier = Modifier, chosenColor: Color = Colors.chosen, onClick: () -> Unit) {
    val focus = LocalFocusManager.current
    Box(
        modifier
            .clip(RoundedCornerShape(5.dp))
            .background(if (chosen) chosenColor else Colors.button)
            .focusProperties { canFocus = false }
            .clickable(enabled = enabled) {
                focus.clearFocus()
                onClick()
            }
            .padding(horizontal = 9.dp, vertical = 5.dp),
    ) { Label(text, color = if (enabled) Colors.text else Colors.faint) }
}

/** A one-line text field that calls [onEnter] and gives up the focus on Enter. */
@Composable
fun Field(state: Annotator, initial: String, hint: String, modifier: Modifier = Modifier, clearOnEnter: Boolean = false, onEnter: (String) -> Unit) {
    val text = remember(initial) { TextFieldState(initial) }
    val focus = LocalFocusManager.current
    BasicTextField(
        text,
        modifier
            .border(1.dp, Colors.button, RoundedCornerShape(5.dp))
            .padding(horizontal = 8.dp, vertical = 5.dp)
            .onFocusChanged { state.isTyping = it.isFocused }
            .onPreviewKeyEvent { event ->
                val enter = event.key == Key.Enter || event.key == Key.NumPadEnter
                if (event.type == KeyEventType.KeyDown && enter) {
                    onEnter(text.text.toString())
                    if (clearOnEnter) text.clearText()
                    focus.clearFocus()
                }
                if (event.type == KeyEventType.KeyDown && event.key == Key.Escape) {
                    text.setTextAndPlaceCursorAtEnd(initial)
                    focus.clearFocus()
                }
                enter || event.key == Key.Escape
            },
        lineLimits = TextFieldLineLimits.SingleLine,
        textStyle = TextStyle(Colors.text, 13.sp),
        cursorBrush = SolidColor(Colors.text),
        decorator = { field ->
            Box {
                if (text.text.isEmpty()) Label(hint, color = Colors.faint)
                field()
            }
        },
    )
}
