package symphora.desktop.accompanist

import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import symphora.desktop.audio.AUDIO_EXTENSIONS

fun main() = application {
    val scope = rememberCoroutineScope()
    val state = remember {
        val folder = System.getProperty("symphora.folder")?.let(::File) ?: File(System.getProperty("user.home"), "Symphora")
        Accompanist(ConcertFiles(folder), scope)
    }
    Window(
        onCloseRequest = {
            state.stopSeparating()
            state.close()
            exitApplication()
        },
        state = rememberWindowState(size = DpSize(1300.dp, 800.dp)),
        title = "Symphora accompanist",
        onKeyEvent = { shortcut(state, it) },
    ) {
        AccompanistScreen(
            state,
            chooseConcert = { chooseRecording(window, "Choose a recording with piano and orchestra")?.let(state::add) },
            chooseSolo = { chooseRecording(window, "Choose a recording of a pianist")?.let(state::addSoloRecording) },
        )
    }
}

private fun chooseRecording(parent: Frame, title: String): File? {
    val dialog = FileDialog(parent, title, FileDialog.LOAD)
    // Windows shows only files that match this.
    dialog.file = AUDIO_EXTENSIONS.joinToString(";") { "*.$it" }
    dialog.isVisible = true
    return dialog.files.firstOrNull()
}
