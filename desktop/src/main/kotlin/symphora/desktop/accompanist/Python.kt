package symphora.desktop.accompanist

import java.io.DataOutputStream
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.concurrent.thread
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** Starts the programs in `ml/`, which separate recordings and run the trained models. */
class Python(private val folder: File) {
    private val program = File(folder, "ml/.venv/Scripts/python.exe")

    /** Why it cannot be used, or null. */
    val obstacle: String?
        get() = if (program.exists()) null else "Python is not installed yet: run ml/setup.ps1 (see CLAUDE.md)"

    /** The tuning of a recording in cents above A = 440 Hz, or null if it is not clear. Takes some seconds. */
    fun tuningOf(recording: File): Double? {
        if (obstacle != null) return null
        val process = start("tracker.tuning", recording.absolutePath)
        return process.inputStream.bufferedReader().readText().trim().toDoubleOrNull()
    }

    fun start(module: String, vararg arguments: String): Process {
        val log = File(folder, "data/logs/$module.txt").also { it.parentFile.mkdirs() }
        return ProcessBuilder(program.path, "-W", "ignore", "-u", "-m", module, *arguments)
            .directory(File(folder, "ml"))
            .redirectError(log)
            .start()
    }

    /** The last line that the module wrote about what went wrong. */
    fun complaint(module: String): String =
        File(folder, "data/logs/$module.txt").takeIf { it.exists() }?.readLines()?.lastOrNull { it.isNotBlank() } ?: "it stopped"
}

/** Splits a recording; it goes on where it stopped before. */
class Separation(private val python: Python, recording: File, target: File, onProgress: (String, Double?) -> Unit, onEnd: (String?) -> Unit) {
    @Volatile private var cancelled = false
    private val process = python.start(MODULE, recording.absolutePath, target.absolutePath)

    init {
        // Do not outlive the app.
        Runtime.getRuntime().addShutdownHook(Thread { process.destroy() })
        thread(name = "separation", isDaemon = true) {
            var done = false
            process.inputStream.bufferedReader().forEachLine { line ->
                when {
                    line.startsWith("progress ") -> onProgress("Separating piano and orchestra", line.substringAfter(' ').toDoubleOrNull())
                    line.startsWith("status ") -> onProgress(line.substringAfter(' '), null)
                    line == "done" -> done = true
                }
            }
            process.waitFor()
            onEnd(if (done || cancelled) null else "Separating failed: ${python.complaint(MODULE)}")
        }
    }

    fun cancel() {
        cancelled = true
        process.destroy()
    }

    private companion object {
        const val MODULE = "tracker.separate"
    }
}

/** What the orchestra should do, as decided on the sound that was played at [time]. */
class Decision(
    /** Of the moment the soloist played it, in terms of [System.nanoTime]. */
    val time: Long,
    /** Where the orchestra should be at that moment, in seconds of the recording. */
    val position: Double,
    val speed: Double,
    val state: String,
    /** Where the soloist is. */
    val soloist: Double,
    val alike: Double,
    /** Loudness of the soloist in decibels, 0 being the loudest possible. */
    val level: Double,
    /** By how many cents (hundredths of a semitone) to raise the orchestra, to be in tune with the soloist. */
    val tuning: Double = 0.0,
    /** The soloist seems to play, but too softly to be followed. */
    val faint: Boolean = false,
)

/** Where a report is: in which session, and its number there, from 0. */
class StoredReport(val session: String, val number: Int)

/** The running tracker for one concerto. */
class FollowerProcess(private val python: Python, concert: File, onReady: (List<ClosedRange<Double>>) -> Unit, onReported: (StoredReport?) -> Unit, onFailure: (String) -> Unit) {
    private class Sent(val session: Int, val time: Long)

    private val process = python.start(MODULE, concert.absolutePath)
    private val output = DataOutputStream(process.outputStream.buffered())
    private val sent = ConcurrentLinkedQueue<Sent>()
    private var session = 0
    @Volatile private var onDecision: (Decision) -> Unit = {}
    @Volatile private var closed = false

    init {
        Runtime.getRuntime().addShutdownHook(Thread { process.destroy() })
        thread(name = "follower", isDaemon = true) {
            process.inputStream.bufferedReader().forEachLine { line ->
                val answer = Json.parseToJsonElement(line).jsonObject
                if (answer["ready"]?.jsonPrimitive?.boolean == true) {
                    onReady(answer.getValue("rests").jsonArray.map { it.jsonArray[0].jsonPrimitive.double..it.jsonArray[1].jsonPrimitive.double })
                } else if ("reported" in answer) {
                    onReported(
                        if (answer.getValue("reported").jsonPrimitive.boolean) StoredReport(answer.getValue("session").jsonPrimitive.content, answer.getValue("number").jsonPrimitive.int) else null,
                    )
                } else {
                    // Answers come in the order of the questions.
                    val question = sent.remove()
                    if (question.session == synchronized(this) { session }) onDecision(answer.toDecision(question.time))
                }
            }
            if (!closed) onFailure("The tracker failed: ${python.complaint(MODULE)}")
        }
    }

    private fun JsonObject.toDecision(time: Long): Decision {
        fun number(name: String) = getValue(name).jsonPrimitive.double
        return Decision(time, number("position"), number("speed"), getValue("state").jsonPrimitive.content, number("soloist"), number("alike"), number("level"), number("tuning"), getValue("faint").jsonPrimitive.boolean)
    }

    /**
     * Follows a new performance, which begins at [start] seconds in the recording. [tuning] is that of the
     * soloist in cents, if it is known already.
     */
    @Synchronized
    fun begin(start: Double, threshold: Double?, tuning: Double?, onDecision: (Decision) -> Unit) {
        session++
        this.onDecision = onDecision
        command("""{"start": $start, "threshold": $threshold, "tuning": $tuning}""")
    }

    /** Sound softer than [threshold] decibels counts as silence. If null, the tracker finds out what is silence. */
    @Synchronized
    fun setThreshold(threshold: Double?) = command("""{"threshold": $threshold}""")

    /** The orchestra comes in now: after the cadenza or solo that is being played. */
    @Synchronized
    fun cue() = command("""{"cue": true}""")

    /** Remembers with the session that something strange happened now, while [playhead] was heard. */
    @Synchronized
    fun report(playhead: Double) = command("""{"report": {"playhead": $playhead}}""")

    private fun command(json: String) {
        output.writeByte('c'.code)
        output.write("$json\n".toByteArray())
        output.flush()
    }

    /** The next block of sound: [BLOCK] samples of 16 bits, played at [time]. */
    @Synchronized
    fun hear(block: ByteArray, time: Long) {
        sent += Sent(session, time)
        output.writeByte('s'.code)
        output.write(block)
        output.flush()
    }

    fun close() {
        closed = true
        process.destroy()
    }

    companion object {
        /** Samples per block: the tracker takes 20 steps per second. */
        const val BLOCK = 2205
        private const val MODULE = "tracker.live"
    }
}
