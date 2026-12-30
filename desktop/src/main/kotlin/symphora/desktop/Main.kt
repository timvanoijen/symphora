package symphora.desktop

import androidx.compose.foundation.draganddrop.dragAndDropTarget
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draganddrop.DragAndDropEvent
import androidx.compose.ui.draganddrop.DragAndDropTarget
import androidx.compose.ui.draganddrop.DragData
import androidx.compose.ui.draganddrop.dragData
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import java.net.URI
import symphora.desktop.audio.AUDIO_EXTENSIONS

@OptIn(ExperimentalComposeUiApi::class)
fun main() = application {
    val scope = rememberCoroutineScope()
    val state = remember {
        val folder = System.getProperty("symphora.folder")?.let(::File) ?: File(System.getProperty("user.home"), "Symphora")
        Annotator(PieceFiles(folder), scope)
    }
    Window(
        onCloseRequest = ::exitApplication,
        state = rememberWindowState(size = DpSize(1300.dp, 800.dp)),
        title = "Symphora annotations",
        onKeyEvent = { shortcut(state, it) },
    ) {
        Menus(state, chooseFiles = { state.importTracks(chooseAudioFiles(window)) })
        val dropTarget = remember {
            object : DragAndDropTarget {
                override fun onDrop(event: DragAndDropEvent): Boolean {
                    val data = event.dragData() as? DragData.FilesList ?: return false
                    state.importTracks(data.readFiles().map { File(URI(it)) })
                    return true
                }
            }
        }
        Box(
            Modifier.fillMaxSize().dragAndDropTarget(
                shouldStartDragAndDrop = { state.piece != null && it.dragData() is DragData.FilesList },
                target = dropTarget,
            ),
        ) {
            AnnotatorScreen(state, chooseFiles = { state.importTracks(chooseAudioFiles(window)) })
        }
    }
}

private fun chooseAudioFiles(parent: Frame): List<File> {
    val dialog = FileDialog(parent, "Choose one or more recordings", FileDialog.LOAD)
    dialog.isMultipleMode = true
    // Windows shows only files that match this.
    dialog.file = AUDIO_EXTENSIONS.joinToString(";") { "*.$it" }
    dialog.isVisible = true
    return dialog.files.toList()
}
