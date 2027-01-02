package symphora.desktop.accompanist

import java.io.File
import java.io.IOException
import java.util.Properties

/** Remembers in [file] which input and output were chosen, by name, and other choices, for the next time the app is opened. */
class ChosenDevices(private val file: File) {
    private val names = Properties()

    init {
        try {
            if (file.exists()) file.reader().use(names::load)
        } catch (_: IOException) {
            // Then nothing was chosen.
        } catch (_: IllegalArgumentException) {
            // The same for a damaged file.
        }
    }

    var input: String?
        get() = names.getProperty("input")
        set(value) = save("input", value)

    var output: String?
        get() = names.getProperty("output")
        set(value) = save("output", value)

    var reporting: Boolean
        get() = names.getProperty("reporting") == "true"
        set(value) = save("reporting", value.toString())

    /** Microphones differ in loudness and delay, so each input has its own. */
    fun thresholdOf(input: String): Double? = names.getProperty("threshold.$input")?.toDoubleOrNull()
    fun setThreshold(input: String, decibels: Double) = save("threshold.$input", decibels.toString())
    fun isAutomatic(input: String) = names.getProperty("automatic.$input") != "false"
    fun setAutomatic(input: String, on: Boolean) = save("automatic.$input", on.toString())
    fun delayOf(input: String): Int? = names.getProperty("delay.$input")?.toIntOrNull()
    fun setDelay(input: String, milliseconds: Int) = save("delay.$input", milliseconds.toString())

    private fun save(key: String, name: String?) {
        if (name == null) names.remove(key) else names.setProperty(key, name)
        try {
            file.parentFile.mkdirs()
            file.writer().use { names.store(it, null) }
        } catch (_: IOException) {
            // It still counts until the app is closed.
        }
    }
}
