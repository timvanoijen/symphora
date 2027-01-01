package symphora.desktop.audio

import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import javax.sound.sampled.DataLine
import javax.sound.sampled.Mixer
import javax.sound.sampled.SourceDataLine

/** Where sound is played: a device, or what Windows uses when [mixer] is null. */
class Output(val name: String, private val mixer: Mixer.Info?) {
    /** A line for [format] that still has to be opened. */
    fun line(): SourceDataLine = if (mixer == null) AudioSystem.getSourceDataLine(format) else AudioSystem.getSourceDataLine(format, mixer)

    companion object {
        val format = AudioFormat(RATE.toFloat(), 16, 2, true, false)
        val standard = Output("Windows default", null)

        /** What DirectSound calls the default, which [standard] already stands for. */
        private const val PRIMARY = "Primary Sound Driver"

        /** All that are connected now, [standard] first. */
        fun all(): List<Output> = listOf(standard) + AudioSystem.getMixerInfo().filter { info ->
            info.name != PRIMARY && AudioSystem.getMixer(info).isLineSupported(DataLine.Info(SourceDataLine::class.java, format))
        }.map { Output(it.name, it) }
    }
}
