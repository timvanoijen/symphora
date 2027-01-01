package symphora.desktop.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Plays a recording at a varying speed without changing its pitch (WSOLA: overlapping pieces of the
 * original, each shifted slightly so that it continues the previous one smoothly). The sound stays
 * within about 12 ms of the requested position; at normal speed the samples pass through unchanged.
 * It can also be tuned higher or lower, by playing the pieces themselves faster or slower.
 */
class Stretcher(private val samples: ShortArray) {
    private var natural: Double? = null
    private val tail = FloatArray(HOP)

    /**
     * Writes the next [HOP] samples to [output], playing the recording at [sourceTime] seconds, with all
     * frequencies multiplied by [pitch].
     */
    fun next(sourceTime: Double, output: FloatArray, pitch: Double = 1.0) {
        val target = (sourceTime * RATE).toInt()
        val continuation = natural
        val start = when {
            continuation == null -> target.toDouble()
            abs(continuation - target) <= TOLERANCE -> continuation
            else -> bestMatch(continuation.roundToInt(), target).toDouble()
        }
        for (i in 0 until HOP) {
            output[i] = tail[i] + FADE_IN[i] * between(start + i * pitch)
            tail[i] = (1 - FADE_IN[i]) * between(start + (HOP + i) * pitch)
        }
        natural = start + HOP * pitch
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

    private fun between(position: Double) = samples.between(position)

    private fun sample(index: Int) = samples.sample(index)

    companion object {
        const val HOP = 1024
        private const val SEARCH = 512
        private const val TOLERANCE = 256
        private val FADE_IN = FloatArray(HOP) { (0.5 - 0.5 * cos(PI * (it + 0.5) / HOP)).toFloat() }
    }
}

/** The sound between two samples, on a smooth curve through the four around it. */
internal fun ShortArray.between(position: Double): Float {
    val index = floor(position).toInt()
    val part = (position - index).toFloat()
    val b = sample(index)
    if (part == 0f) return b
    val a = sample(index - 1)
    val c = sample(index + 1)
    val d = sample(index + 2)
    return b + 0.5f * part * (c - a + part * (2 * a - 5 * b + 4 * c - d + part * (3 * (b - c) + d - a)))
}

/** Silence outside the recording. */
private fun ShortArray.sample(index: Int): Float = if (index in indices) this[index] / 32768f else 0f
