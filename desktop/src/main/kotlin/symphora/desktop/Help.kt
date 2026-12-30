package symphora.desktop

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val guide = listOf(
    "1. Load" to "Create a piece on the left and drop its recordings on the window. Show one track as upper and one as lower.",
    "2. Start and end" to "Click where the music starts and press S, then where it ends and press E. Do this in both tracks.",
    "3. Place marks automatically" to "Flag one track as reference and choose Estimate > Place marks in all tracks. It replaces all marks between start and end, " +
        "with more marks where the playing is freer. Orange bands could not be matched: press G to hear the next one, drag its dashed marks into place, " +
        "and press Enter when nothing is selected to say that it is fine.",
    "Or mark the upper track yourself" to "Press M while listening, or double-click. Marks can be anywhere, not only at measures.",
    "Estimate the lower marks" to "Press Ctrl+D for the whole track, or drag across a part and press D. The upper marks never change; " +
        "lower marks in that part are replaced. For a part, the nearest marks around it are taken as correct, so check those first.",
    "4. Check and correct" to "Purple marks are estimates in doubt. Press G to hear the next one, then Enter if it is right. " +
        "Not every mistake is found, so also play both tracks together. Drag a lower mark onto the right spot; the waveform is stretched again when you let go.",
    "More tracks help" to "Ctrl+D also compares with every other track that has a start and end. Place those first: it makes estimates and doubts more reliable.",
    "Dashed marks" to "Marks that this track does not have yet, shown where they are expected. Drag one, press Enter to accept it, or press N to place the next one at the playhead.",
    "Reference and Done" to "Reminders for yourself. They change nothing else.",
    "Saving" to "Every change is saved at once.",
)

private val shortcuts = listOf(
    "Space" to "Play or pause",
    "Left, Right" to "Move 1 s (Shift: 0.1 s)",
    "Up, Down" to "Work in the upper or lower track",
    "S, E" to "Place start, end",
    "M, double-click" to "Add a mark",
    "N" to "Place the next dashed mark",
    "Enter" to "Accept the selected dashed or purple mark, or the orange band",
    "Comma, period" to "Move the mark 10 ms (Shift: 1 ms)",
    "Ctrl+D" to "Estimate all lower marks",
    "D" to "Estimate the lower marks in the selected part",
    "G" to "Hear the next purple mark or orange band",
    "Drag" to "Loop a part and select its marks",
    "L" to "Loop between the marks around the playhead",
    "P" to "Loop around the selected mark",
    "Ctrl+click, Shift+click" to "Select more marks",
    "Del" to "Clear marks in this track",
    "Shift+Del" to "Delete marks in all tracks",
    "Ctrl+Z, Ctrl+Y" to "Undo, redo",
    "Wheel, Shift+wheel" to "Zoom, scroll",
    "F" to "Show the whole recording",
    "Esc" to "Deselect, or close this help",
)

@Composable
fun Help(state: Annotator, modifier: Modifier = Modifier) {
    Column(modifier.verticalScroll(rememberScrollState()).padding(20.dp), Arrangement.spacedBy(14.dp)) {
        Button("Close help (Esc)") { state.showHelp = false }
        Row(horizontalArrangement = Arrangement.spacedBy(40.dp)) {
            Column(Modifier.weight(1f), Arrangement.spacedBy(12.dp)) {
                for ((title, text) in guide) Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Label(title, size = 14.sp)
                    Label(text, color = Colors.faint, lines = 6)
                }
            }
            Column(Modifier.weight(1f), Arrangement.spacedBy(5.dp)) {
                for ((keys, action) in shortcuts) Row {
                    Label(keys, Modifier.width(170.dp))
                    Label(action, color = Colors.faint, lines = 2)
                }
            }
        }
    }
}
