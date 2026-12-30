package symphora.desktop

import androidx.compose.runtime.Composable
import androidx.compose.ui.window.FrameWindowScope
import androidx.compose.ui.window.MenuBar

/**
 * The menu bar of the window. Keys are only named here and handled in [shortcut]: a real menu
 * shortcut would also react while typing in a text field.
 */
@Composable
fun FrameWindowScope.Menus(state: Annotator, chooseFiles: () -> Unit) = MenuBar {
    val selected = state.selectedMarks.isNotEmpty()
    Menu("File") {
        Item("Add recordings…", enabled = state.piece != null && state.busy == null, onClick = chooseFiles)
    }
    Menu("Edit") {
        Item("Undo   (Ctrl+Z)") { state.undo() }
        Item("Redo   (Ctrl+Y)") { state.redo() }
        Separator()
        Item("Accept dashed mark   (Enter)", enabled = selected) { state.acceptSelected() }
        Item("Clear selected marks in the active track   (Del)", enabled = selected) { state.unplaceSelected() }
        Item("Delete selected marks in all tracks   (Shift+Del)", enabled = selected) { state.removeSelected() }
    }
    Menu("Estimate") {
        val canPlace = state.placementObstacle == null && state.busy == null
        Menu("Place marks in all tracks", enabled = canPlace) {
            Item("Precise: within 50 ms, most marks") { state.placeAutomatically(0.05) }
            Item("Normal: within 100 ms") { state.placeAutomatically(0.1) }
            Item("Coarse: within 200 ms, fewest marks") { state.placeAutomatically(0.2) }
        }
        state.placementObstacle?.let { Item(it, enabled = false) {} }
        Separator()
        val obstacle = state.estimateObstacle
        val ready = obstacle == null && state.busy == null
        Item("All marks of the active track, from start to end   (Ctrl+D)", enabled = ready) { state.estimateAll() }
        Item("Its marks in the selected part   (D)", enabled = ready && state.loop != null) { state.estimateSegment() }
        Item("Check next purple mark or orange band   (G)", enabled = state.piece?.tracks.orEmpty().any { it.doubtful.isNotEmpty() || it.unmatched.isNotEmpty() }) { state.checkNext() }
        val hint = obstacle ?: if (state.loop == null) "Drag across a waveform to select a part" else null
        if (hint != null) {
            Separator()
            Item(hint, enabled = false) {}
        }
    }
    Menu("Playback") {
        Item("Loop between marks   (L)") { state.loopSegment() }
        Item("Loop around selected mark   (P)", enabled = state.selectedMark != null) { state.loopAroundMark() }
        CheckboxItem("Reference left, active track right", state.splitEars) { state.splitEars = it }
    }
    Menu("View") {
        Item("Show the whole recording   (F)") { state.fit() }
        Item("Zoom in") { state.zoom(1.5) }
        Item("Zoom out") { state.zoom(1 / 1.5) }
    }
    Menu("Help") {
        Item("Guide and shortcuts   (F1)") { state.showHelp = true }
    }
}
