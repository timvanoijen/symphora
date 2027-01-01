package symphora.desktop

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import symphora.core.Piece

/** The files under the Symphora [folder]: `annotations/<piece>.json` and `data/training/annotated/<piece>/<track>.wav`. */
class PieceFiles(val folder: File) {
    private val annotations = File(folder, "annotations")

    /** Ids of all pieces on disk. */
    fun list(): List<String> =
        annotations.listFiles { file -> file.extension == "json" }.orEmpty().map { it.nameWithoutExtension }.sorted()

    fun load(id: String): Piece = Piece.fromJson(File(annotations, "$id.json").readText())

    fun save(id: String, piece: Piece) {
        annotations.mkdirs()
        val temporary = File(annotations, "$id.json.part")
        temporary.writeText(piece.toJson())
        Files.move(temporary.toPath(), File(annotations, "$id.json").toPath(), StandardCopyOption.REPLACE_EXISTING)
    }

    fun audio(path: String) = File(folder, path)

    /** A free track id for [name], together with the path for its audio. */
    fun newTrack(pieceId: String, name: String, taken: Collection<String>): Pair<String, String> {
        val base = slug(name)
        val id = generateSequence(1) { it + 1 }.map { if (it == 1) base else "$base-$it" }
            .first { it !in taken && !audio("data/training/annotated/$pieceId/$it.wav").exists() }
        return id to "data/training/annotated/$pieceId/$id.wav"
    }
}

/** A name that is safe to use as a file name everywhere. */
fun slug(name: String): String = java.text.Normalizer.normalize(name, java.text.Normalizer.Form.NFD)
    .lowercase()
    .replace(Regex("\\p{M}+"), "")
    .replace(Regex("[^a-z0-9]+"), "-")
    .trim('-')
    .ifEmpty { "untitled" }
