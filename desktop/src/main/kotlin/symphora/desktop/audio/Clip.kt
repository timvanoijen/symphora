package symphora.desktop.audio

import kotlin.math.abs
import kotlin.math.sqrt

/** A recording in memory: mono samples at [RATE], ready to draw and play. */
class Clip(val samples: ShortArray) {
    val duration: Double = samples.size.toDouble() / RATE

    /** Loudest sample, 0 to 1. */
    val peak: Float = (samples.maxOfOrNull { abs(it.toInt()) } ?: 0) / 32768f

    /** Brings recordings to a similar loudness. */
    val gain: Float = run {
        val rms = sqrt(samples.sumOf { it.toDouble() * it } / samples.size.coerceAtLeast(1)) / 32768
        if (rms == 0.0) 1f else (0.1 / rms).coerceAtMost(8.0).toFloat()
    }

    // levels[k] holds the lowest and highest sample of every block of BLOCK * 4^k samples.
    private val levels: List<ShortArray> = buildList {
        add(collect((samples.size + BLOCK - 1) / BLOCK, BLOCK, samples.size, { samples[it] }, { samples[it] }))
        while (last().size > 2 * 64) {
            val below = last()
            val count = below.size / 2
            add(collect((count + 3) / 4, 4, count, { below[2 * it] }, { below[2 * it + 1] }))
        }
    }

    private inline fun collect(blocks: Int, size: Int, end: Int, low: (Int) -> Short, high: (Int) -> Short): ShortArray {
        val result = ShortArray(blocks * 2)
        for (block in 0 until blocks) {
            var min = Short.MAX_VALUE
            var max = Short.MIN_VALUE
            for (i in block * size until minOf((block + 1) * size, end)) {
                if (low(i) < min) min = low(i)
                if (high(i) > max) max = high(i)
            }
            result[2 * block] = min
            result[2 * block + 1] = max
        }
        return result
    }

    /** Lowest and highest sample (-1 to 1) between two moments, or null outside the recording. */
    fun extremes(from: Double, to: Double): ClosedFloatingPointRange<Float>? {
        val first = (from * RATE).toInt().coerceAtLeast(0)
        val last = (to * RATE).toInt().coerceAtMost(samples.size - 1)
        if (to < 0 || first > last) return null
        var min = Short.MAX_VALUE
        var max = Short.MIN_VALUE
        if (last - first < 2 * BLOCK) {
            for (i in first..last) {
                if (samples[i] < min) min = samples[i]
                if (samples[i] > max) max = samples[i]
            }
        } else {
            var level = 0
            var size = BLOCK
            while (level + 1 < levels.size && last - first >= size * 8) {
                level++
                size *= 4
            }
            for (block in first / size..last / size) {
                if (levels[level][2 * block] < min) min = levels[level][2 * block]
                if (levels[level][2 * block + 1] > max) max = levels[level][2 * block + 1]
            }
        }
        return min / 32768f..max / 32768f
    }

    private companion object {
        const val BLOCK = 256
    }
}
