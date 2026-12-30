package symphora.desktop.audio

import java.io.BufferedInputStream
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import javax.sound.sampled.AudioFileFormat
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioInputStream
import javax.sound.sampled.AudioSystem

/** Sample rate of everything in memory and of playback. */
const val RATE = 44100

val AUDIO_EXTENSIONS = setOf("wav", "aif", "aiff", "mp3", "flac")

/**
 * Decodes any supported recording to a 16-bit WAV. Annotations refer to this file, because
 * different MP3 decoders disagree by tens of milliseconds about where a recording begins.
 */
fun convertToWav(source: File, target: File) {
    target.parentFile.mkdirs()
    val temporary = File(target.path + ".part")
    try {
        AudioSystem.getAudioInputStream(source).use { input ->
            decodeTo16Bit(input).use { pcm ->
                // Some decoders report an estimated length; let the writer count instead.
                val unknownLength = AudioSystem.NOT_SPECIFIED.toLong()
                AudioSystem.write(AudioInputStream(pcm, pcm.format, unknownLength), AudioFileFormat.Type.WAVE, temporary)
            }
        }
        Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
    } finally {
        temporary.delete()
    }
}

private fun decodeTo16Bit(input: AudioInputStream): AudioInputStream {
    val format = input.format
    val isPcm = format.encoding in listOf(
        AudioFormat.Encoding.PCM_SIGNED, AudioFormat.Encoding.PCM_UNSIGNED, AudioFormat.Encoding.PCM_FLOAT,
    )
    val pcm = if (isPcm) input else {
        val bits = if (format.sampleSizeInBits > 0) format.sampleSizeInBits else 16
        AudioSystem.getAudioInputStream(pcmFormat(format, bits), input)
    }
    val wanted = pcmFormat(format, 16)
    return if (pcm.format.matches(wanted)) pcm else AudioSystem.getAudioInputStream(wanted, pcm)
}

private fun pcmFormat(format: AudioFormat, bits: Int) =
    AudioFormat(format.sampleRate, bits, format.channels, true, false)

/** Reads a WAV written by [convertToWav] as mono at [RATE]. */
fun loadMono(file: File): ShortArray = AudioSystem.getAudioInputStream(file).use { input ->
    val channels = input.format.channels
    val frames = input.frameLength.toInt()
    val mono = ShortArray(frames)
    val stream = BufferedInputStream(input, 1 shl 16)
    val buffer = ByteArray(input.format.frameSize * 8192)
    var frame = 0
    while (frame < frames) {
        val read = stream.readNBytes(buffer, 0, buffer.size) / input.format.frameSize
        if (read == 0) break
        for (i in 0 until minOf(read, frames - frame)) {
            var sum = 0
            for (channel in 0 until channels) {
                val at = (i * channels + channel) * 2
                sum += (buffer[at + 1].toInt() shl 8) or (buffer[at].toInt() and 0xff)
            }
            mono[frame + i] = (sum / channels).toShort()
        }
        frame += read
    }
    resample(mono, input.format.sampleRate.toDouble())
}

/** Linear interpolation: good enough to look at and to check alignment by ear. */
private fun resample(samples: ShortArray, rate: Double): ShortArray {
    if (rate == RATE.toDouble()) return samples
    return ShortArray((samples.size.toDouble() * RATE / rate).toInt()) { i ->
        val position = i * rate / RATE
        val index = position.toInt()
        val next = samples[minOf(index + 1, samples.size - 1)]
        (samples[index] + (next - samples[index]) * (position - index)).toInt().toShort()
    }
}
