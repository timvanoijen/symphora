package symphora.desktop.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sqrt

/**
 * Plays a recording at a varying speed without changing its pitch (WSOLA: overlapping pieces of the
 * original, each shifted slightly so that it continues the previous one smoothly). The sound stays
 * within about 12 ms of the requested position; at normal speed the samples pass through unchanged.
 */
class Stretcher(private val samples: ShortArray) {
    private var natural: Int? = null
    private val tail = FloatArray(HOP)

    /** Writes the next [HOP] samples to [output], playing the recording at [sourceTime] seconds. */
    fun next(sourceTime: Double, output: FloatArray) {
        val target = (sourceTime * RATE).toInt()
        val continuation = natural
        val start = when {
            continuation == null -> target
            abs(continuation - target) <= TOLERANCE -> continuation
            else -> bestMatch(continuation, target)
        }
        for (i in 0 until HOP) {
            output[i] = tail[i] + FADE_IN[i] * sample(start + i)
            tail[i] = (1 - FADE_IN[i]) * sample(start + HOP + i)
        }
        natural = start + HOP
    }

    /** The position near [target] whose sound is most like what would have come next. */
    private fun bestMatch(continuation: Int, target: Int): Int {
        var best = target
        var bestScore = Float.NEGATIVE_INFINITY
        fun consider(candidate: Int, step: Int) {
            var product = 0f
            var energy = 1e-6f
            for (i in 0 until HOP step step) {
                val a = sample(candidate + i)
                product += a * sample(continuation + i)
                energy += a * a
            }
            val score = product / sqrt(energy)
            if (score > bestScore) {
                bestScore = score
                best = candidate
            }
        }
        for (candidate in target - SEARCH..target + SEARCH step 4) consider(candidate, 4)
        val coarse = best
        bestScore = Float.NEGATIVE_INFINITY
        for (candidate in coarse - 3..coarse + 3) consider(candidate, 1)
        return best
    }

    private fun sample(index: Int): Float = if (index in samples.indices) samples[index] / 32768f else 0f

    companion object {
        const val HOP = 1024
        private const val SEARCH = 512
        private const val TOLERANCE = 256
        private val FADE_IN = FloatArray(HOP) { (0.5 - 0.5 * cos(PI * (it + 0.5) / HOP)).toFloat() }
    }
}
