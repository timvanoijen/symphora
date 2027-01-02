package symphora.desktop.accompanist

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

private val shortcuts = listOf(
    "Enter" to "Accompany me, or stop",
    "Space" to "Listen, or stop",
    "C" to "Orchestra in!",
    "R" to "Report a problem, if that is on",
    "Home" to "Start at the beginning",
    "F" to "Show the whole recording",
    "Click" to "Choose where to start",
    "Wheel" to "Zoom (Shift: move)",
)

/** What is set once and then left alone. */
@Composable
fun SettingsPanel(state: Accompanist, close: () -> Unit) {
    Column(Modifier.width(300.dp).fillMaxHeight().background(Look.surface).verticalScroll(rememberScrollState()).padding(18.dp), Arrangement.spacedBy(14.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Words("Settings", Modifier.weight(1f), size = 16.sp, strong = true)
            IconAction("Close settings", { chevron(it, down = false) }, size = 10, onClick = close)
        }
        Section("Listening to you") {
            val level = state.decision?.level
            Switch("Notice by itself when you play", state.automatic, state::changeAutomatic)
            if (state.automatic) Explanation("Your notes are told from the sounds of the room, however soft they are. Turn this off to choose a fixed limit.")
            else Setting("Silence below", "${state.threshold.roundToInt()} dB", ((state.threshold + 80) / 70).toFloat(), { state.changeThreshold(state.threshold + 2 * it) }) {
                state.changeThreshold(-80.0 + 2 * (it * 35).roundToInt())
            }
            if (level != null) Words("You now: ${level.roundToInt()} dB", color = if (state.decision?.state == "following") Look.good else Look.soft, size = 12.sp)
            if (!state.automatic) Explanation("Softer sound is ignored. Keep it above the noise of the room and below your softest playing. It is the red line in your own track.")
            Setting("Input delay", "${state.delay} ms", state.delay / 500f, { state.changeDelay(state.delay + 10 * it) }) { state.changeDelay(10 * (it * 50).roundToInt()) }
            Explanation("Raise it if the orchestra is always late. Not used for a recording.")
        }
        Divider()
        Section("Tuning") {
            Switch("Tune the orchestra to you", state.inTune) { state.inTune = it }
            val cents = state.decision?.tuning?.roundToInt()
            Explanation(
                if (cents == null || !state.inTune) "With a microphone, this starts after some seconds of playing."
                else "Now ${if (cents > 0) "+" else ""}$cents hundredths of a semitone.",
            )
        }
        Divider()
        Section("Finding problems") {
            Switch("Show a report button", state.reporting, state::changeReporting)
            Explanation("A large red button. Press it when the orchestra does something strange: the moment is stored with the recording of your playing, to be looked into later. You can add a few words about it, but need not.")
        }
        Divider()
        Section("Keys and mouse", initially = false) {
            for ((key, what) in shortcuts) Row {
                Words(key, Modifier.width(70.dp), size = 12.sp)
                Words(what, color = Look.soft, size = 12.sp)
            }
        }
    }
}

/** A click on the title folds it. */
@Composable
private fun Section(title: String, initially: Boolean = true, content: @Composable ColumnScope.() -> Unit) {
    var open by remember { mutableStateOf(initially) }
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(8.dp)) {
        Row(
            Modifier.fillMaxWidth().focusProperties { canFocus = false }.clickable(null, null) { open = !open }.padding(vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Words(title, Modifier.weight(1f), strong = true)
            Canvas(Modifier.size(9.dp)) { chevron(Look.soft, down = open) }
        }
        if (open) content()
    }
}

@Composable
private fun Explanation(text: String) = Words(text, color = Look.soft, size = 12.sp, lines = 5)

/** [step] moves it by one step up (1) or down (-1). */
@Composable
private fun Setting(name: String, value: String, share: Float, step: (Int) -> Unit, change: (Float) -> Unit) {
    Column {
        Row {
            Words(name, Modifier.weight(1f))
            Words(value, color = Look.soft)
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(2.dp)) {
            IconAction("$name: less", { minus(it) }) { step(-1) }
            Slider(share, Modifier.weight(1f), onChange = change)
            IconAction("$name: more", { plus(it) }) { step(1) }
        }
    }
}
