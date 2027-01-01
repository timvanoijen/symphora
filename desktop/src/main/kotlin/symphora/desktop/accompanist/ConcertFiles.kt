package symphora.desktop.accompanist

import java.io.File
import symphora.desktop.slug

/**
 * Recordings with orchestra, each in `data/accompaniments/<name>/`: the mix, and the piano and the
 * orchestra that were separated from it.
 */
class ConcertFiles(val folder: File) {
    private val concerts = File(folder, "data/accompaniments")

    /** Which sound devices were chosen last. */
    val devices = File(folder, "data/accompanist.properties")

    fun list(): List<String> =
        concerts.listFiles { file -> File(file, "mix.wav").exists() }.orEmpty().map { it.name }.sorted()

    fun of(name: String) = File(concerts, name)
    fun mix(name: String) = File(of(name), "mix.wav")
    fun piano(name: String) = File(of(name), "piano.wav")
    fun orchestra(name: String) = File(of(name), "orchestra.wav")
    fun isSeparated(name: String) = piano(name).exists() && orchestra(name).exists()

    /** A name for [recording] that is not in use. */
    fun newName(recording: File): String {
        val base = slug(recording.nameWithoutExtension).take(60).trim('-')
        return generateSequence(1) { it + 1 }.map { if (it == 1) base else "$base-$it" }.first { !of(it).exists() }
    }
}
