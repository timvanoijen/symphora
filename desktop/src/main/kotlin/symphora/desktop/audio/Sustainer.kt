package symphora.desktop.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sqrt

/**
 * Plays a recording at a varying speed without changing its pitch, like [Stretcher], but made for an
 * orchestra that plays long notes. It is a phase vocoder: the sound is taken apart into its partials,
 * and each goes on smoothly however slowly the music moves, even when it stands still. [Stretcher]
 * repeats pieces of the sound, which is heard as a flutter in long notes. `ml/tracker/stretch.py` does
 * the same as this.
 */
class Sustainer(private val samples: ShortArray) {
    private val now = Spectrum()
    private val before = Spectrum()

    /** What was written last, before it was windowed. */
    private val written = Spectrum()
    private var last = Double.NaN

    /** Sound to come, to which later pieces are still added. */
    private val coming = FloatArray(SIZE)
    private val strength = FloatArray(BINS)
    private val earlier = FloatArray(BINS)
    private val peaks = IntArray(BINS)

    /**
     * Writes the next [HOP] samples to [output], playing the recording at [sourceTime] seconds while it moves
     * at [speed], with all frequencies multiplied by [pitch].
     */
    fun next(sourceTime: Double, speed: Double, output: FloatArray, pitch: Double = 1.0) {
        // A piece is centred half its length after the moment at which it begins to be heard.
        val place = sourceTime * RATE + speed * SIZE / 2
        if (last.isNaN() || abs(place - last) > JUMP * RATE) {
            // The pieces that would have been sounding already.
            coming.fill(0f)
            last = Double.NaN
            for (back in SIZE / HOP - 1 downTo 1) {
                add(place - back * HOP * speed, pitch)
                shift()
            }
        }
        add(place, pitch)
        coming.copyInto(output, 0, 0, HOP)
        shift()
    }

    private fun shift() {
        coming.copyInto(coming, 0, HOP)
        coming.fill(0f, SIZE - HOP)
    }

    private fun add(place: Double, pitch: Double) {
        now.read(place, pitch)
        if (!last.isNaN()) {
            before.read(place - HOP * pitch, pitch)
            turn()
        }
        last = place
        now.re.copyInto(written.re)
        now.im.copyInto(written.im)
        now.addTo(coming)
    }

    /** Turns the phase of every partial, so that it continues what was written before. */
    private fun turn() {
        for (k in 0 until BINS) {
            strength[k] = now.strength(k)
            earlier[k] = before.strength(k)
        }
        var count = 0
        for (k in 2 until BINS - 2) {
            val here = strength[k]
            if (here > strength[k - 1] && here >= strength[k + 1] && here > strength[k - 2] && here >= strength[k + 2]) peaks[count++] = k
        }
        // Everything around a peak belongs to it and turns along.
        var from = 0
        for (p in 0 until count) {
            val peak = peaks[p]
            val to = if (p == count - 1) BINS else (peak + peaks[p + 1]) / 2 + 1
            // A partial that suddenly grows is a new note, which starts as it was recorded.
            if (strength[peak] <= ATTACK * earlier[peak]) {
                val re = written.re[peak] * before.re[peak] + written.im[peak] * before.im[peak]
                val im = written.im[peak] * before.re[peak] - written.re[peak] * before.im[peak]
                val length = sqrt(re * re + im * im)
                if (length > 0) now.turn(from, to, re / length, im / length)
            }
            from = to
        }
    }

    private inner class Spectrum {
        val re = FloatArray(SIZE)
        val im = FloatArray(SIZE)

        fun read(centre: Double, pitch: Double) {
            for (i in 0 until SIZE) re[i] = samples.between(centre + (i - SIZE / 2) * pitch) * WINDOW[i]
            im.fill(0f)
            FFT.transform(re, im)
        }

        fun strength(k: Int) = sqrt(re[k] * re[k] + im[k] * im[k])

        fun turn(from: Int, to: Int, cosine: Float, sine: Float) {
            for (k in from until to) {
                val r = re[k] * cosine - im[k] * sine
                im[k] = re[k] * sine + im[k] * cosine
                re[k] = r
            }
        }

        /** Overwrites the spectrum. */
        fun addTo(sound: FloatArray) {
            im[0] = 0f
            im[SIZE / 2] = 0f
            for (k in 1 until SIZE / 2) {
                re[SIZE - k] = re[k]
                im[SIZE - k] = -im[k]
            }
            // With the two parts exchanged, the transform is its own inverse.
            FFT.transform(im, re)
            for (i in 0 until SIZE) sound[i] += re[i] * WINDOW[i] / (1.5f * SIZE)
        }
    }

    companion object {
        /** As [Stretcher.HOP]. */
        const val HOP = 1024

        /** Long enough to tell the partials of a low chord apart. */
        private const val SIZE = 4 * HOP
        private const val BINS = SIZE / 2 + 1
        private const val ATTACK = 2f

        /** Moving further than this many seconds at once is a new beginning. */
        private const val JUMP = 0.5
        private val WINDOW = FloatArray(SIZE) { (0.5 - 0.5 * cos(2 * PI * it / SIZE)).toFloat() }
        private val FFT = Fft(SIZE)
    }
}
