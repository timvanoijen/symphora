package symphora.desktop.accompanist

import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import javax.sound.sampled.DataLine
import javax.sound.sampled.Mixer
import javax.sound.sampled.TargetDataLine
import symphora.desktop.audio.Clip
import symphora.desktop.audio.RATE

/** Where the soloist's sound comes from. */
sealed interface SoloInput {
    val name: String

    /** A microphone or another input of the sound card. */
    class Device(override val name: String, val mixer: Mixer.Info) : SoloInput {
        /** Opens it in mono if possible; some devices only offer stereo. */
        fun open(): TargetDataLine {
            val format = formats.first { AudioSystem.getMixer(mixer).isLineSupported(DataLine.Info(TargetDataLine::class.java, it)) }
            return AudioSystem.getTargetDataLine(format, mixer).apply {
                open(format, 4 * FollowerProcess.BLOCK * format.frameSize)
            }
        }
    }

    /** A recording of a pianist, heard as if it were played now. */
    class Recording(override val name: String, val clip: Clip, /** In cents, if known. */ val tuning: Double?) : SoloInput

    companion object {
        private val formats = listOf(1, 2).map { AudioFormat(RATE.toFloat(), 16, it, true, false) }

        fun devices(): List<Device> = AudioSystem.getMixerInfo().filter { info ->
            formats.any { AudioSystem.getMixer(info).isLineSupported(DataLine.Info(TargetDataLine::class.java, it)) }
        }.map { Device(it.name, it) }
    }
}

/** Interleaved 16-bit stereo as mono. */
fun toMono(stereo: ByteArray): ByteArray {
    val mono = ByteArray(stereo.size / 2)
    for (i in 0 until mono.size / 2) {
        fun sample(at: Int) = (stereo[at + 1].toInt() shl 8) or (stereo[at].toInt() and 0xff)
        val value = (sample(4 * i) + sample(4 * i + 2)) / 2
        mono[2 * i] = value.toByte()
        mono[2 * i + 1] = (value shr 8).toByte()
    }
    return mono
}
