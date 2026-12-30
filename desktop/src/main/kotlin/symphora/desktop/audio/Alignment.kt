package symphora.desktop.audio

import java.util.stream.IntStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import symphora.core.TimeMap

private const val WINDOW = 4096
private const val HOP = 882
private const val SECONDS_PER_FRAME = HOP.toDouble() / RATE

/** Half the width, in frames, of the band around the rough path that is searched precisely. */
private const val BAND = 75
private const val MAX_ROUGH_FRAMES = 3000

/**
 * Finds which moments of two performances of the same music correspond, between a start and an end
 * that are known to match. Dynamic time warping on harmony (which pitch classes sound) and onsets
 * (which pitch classes begin); first roughly over everything, then every 20 ms close to the rough path.
 */
fun align(a: ShortArray, aRange: ClosedRange<Double>, b: ShortArray, bRange: ClosedRange<Double>): TimeMap {
    val ends = listOf(aRange.start to bRange.start, aRange.endInclusive to bRange.endInclusive)
    val x = features(a, aRange)
    val y = features(b, bRange)
    if (x.size < 3 || y.size < 3) return TimeMap(ends)

    val factor = max(10, max(x.size, y.size) / MAX_ROUGH_FRAMES + 1)
    val roughX = average(x, factor)
    val roughY = average(y, factor)
    val rough = warp(roughX, roughY, IntArray(roughX.size), IntArray(roughX.size) { roughY.size - 1 })

    val low = IntArray(x.size) { Int.MAX_VALUE }
    val high = IntArray(x.size)
    for ((i, j) in rough) {
        for (row in i * factor until min((i + 1) * factor, x.size)) {
            low[row] = min(low[row], max(0, j * factor - BAND))
            high[row] = max(high[row], min(y.size - 1, (j + 1) * factor + BAND))
        }
    }
    val path = warp(x, y, low, high)

    // One moment of b for every frame of a, smoothed a little because steps are whole frames.
    val sums = DoubleArray(x.size)
    val counts = IntArray(x.size)
    for ((i, j) in path) {
        sums[i] += j.toDouble()
        counts[i]++
    }
    val matched = DoubleArray(x.size) { sums[it] / counts[it] }
    val points = mutableListOf(ends[0])
    for (i in 1 until x.size - 1) {
        val reach = minOf(2, i, x.size - 1 - i)
        val frame = (i - reach..i + reach).sumOf { matched[it] } / (2 * reach + 1)
        val point = aRange.start + i * SECONDS_PER_FRAME to bRange.start + frame * SECONDS_PER_FRAME
        val fits = point.second > points.last().second + 1e-6 && point.second < ends[1].second - 1e-6
        if (fits && point.first < ends[1].first - 1e-6) points += point
    }
    return TimeMap(points + ends[1])
}

/** The cheapest path from corner to corner, with row i restricted to columns low[i]..high[i]. */
private fun warp(x: List<FloatArray>, y: List<FloatArray>, low: IntArray, high: IntArray): List<Pair<Int, Int>> {
    val steps = Array(x.size) { ByteArray(high[it] - low[it] + 1) }
    var above = FloatArray(0)
    for (i in x.indices) {
        val row = FloatArray(steps[i].size)
        for (j in low[i]..high[i]) {
            val cost = distance(x[i], y[j])
            fun aboveAt(column: Int) =
                if (i > 0 && column in low[i - 1]..high[i - 1]) above[column - low[i - 1]] else Float.POSITIVE_INFINITY
            // A diagonal step advances both, so it may cost more; slightly less than two single steps
            // together, so that the path does not take needless detours.
            var best = if (i == 0 && j == 0) cost else aboveAt(j - 1) + 2 * cost
            var step = DIAGONAL
            val vertical = aboveAt(j) + 1.5f * cost
            if (vertical < best) {
                best = vertical
                step = VERTICAL
            }
            val horizontal = if (j > low[i]) row[j - 1 - low[i]] + 1.5f * cost else Float.POSITIVE_INFINITY
            if (horizontal < best) {
                best = horizontal
                step = HORIZONTAL
            }
            row[j - low[i]] = best
            steps[i][j - low[i]] = step
        }
        above = row
    }
    val path = mutableListOf<Pair<Int, Int>>()
    var i = x.size - 1
    var j = y.size - 1
    while (true) {
        path += i to j
        if (i == 0 && j == 0) break
        val step = steps[i][j - low[i]]
        if (step != HORIZONTAL) i--
        if (step != VERTICAL) j--
    }
    return path.asReversed()
}

private const val DIAGONAL: Byte = 0
private const val VERTICAL: Byte = 1
private const val HORIZONTAL: Byte = 2

/** 0 for the same sound: difference in harmony plus difference in onsets. The first 12 values have length 1. */
private fun distance(a: FloatArray, b: FloatArray): Float {
    var harmony = 1f
    for (k in 0 until 12) harmony -= a[k] * b[k]
    var onsets = 0f
    for (k in 12 until 24) onsets += (a[k] - b[k]) * (a[k] - b[k])
    return harmony + sqrt(onsets) + 1e-4f
}

private fun average(frames: List<FloatArray>, factor: Int): List<FloatArray> = frames.chunked(factor) { part ->
    val sum = FloatArray(24)
    for (frame in part) for (k in 0 until 24) sum[k] += frame[k] / part.size
    normalizeHarmony(sum)
    sum
}

/** Every 20 ms: 12 values for harmony, then 12 for onsets that fade out over about 0.2 s. */
private fun features(samples: ShortArray, range: ClosedRange<Double>): List<FloatArray> {
    val count = ((range.endInclusive - range.start) / SECONDS_PER_FRAME).toInt() + 1
    val first = (range.start * RATE).roundToInt()
    val fft = Fft(WINDOW)
    val spectra = arrayOfNulls<FloatArray>(count)
    IntStream.range(0, count).parallel().forEach { spectra[it] = fft.magnitudes(samples, first + it * HOP - WINDOW / 2) }
    val tuning = tuning(spectra)
    val pitchOf = IntArray(WINDOW / 2) { bin ->
        val frequency = bin * RATE.toDouble() / WINDOW
        if (frequency < 60 || frequency > 5000) -1 else (69 + 12 * log2(frequency / 440) - tuning).roundToInt()
    }
    val pitches = spectra.map { spectrum ->
        FloatArray(128).also { energy ->
            for (bin in pitchOf.indices) if (pitchOf[bin] >= 0) energy[pitchOf[bin]] += spectrum!![bin] * spectrum[bin]
        }
    }
    val loudest = pitches.maxOf { it.max() }.coerceAtLeast(1e-9f)
    for (energy in pitches) for (p in energy.indices) energy[p] = ln(1 + 1000 * sqrt(energy[p] / loudest))

    val onsets = List(count) { t ->
        FloatArray(12).also { onset ->
            if (t > 0) for (p in 0 until 128) onset[p % 12] += max(0f, pitches[t][p] - pitches[max(0, t - 2)][p])
        }
    }
    // Relative to the strongest onset within a second, so that soft passages count too.
    val strength = onsets.map { onset -> sqrt(onset.sumOf { it.toDouble() * it }).toFloat() }
    val typical = strength.average().toFloat().coerceAtLeast(1e-6f)
    val fading = FloatArray(12)
    return List(count) { t ->
        val local = (max(0, t - 50)..min(count - 1, t + 50)).maxOf { strength[it] }
        val scale = 1 / max(local, 0.5f * typical)
        FloatArray(24).also { feature ->
            for (p in 0 until 128) feature[p % 12] += pitches[t][p]
            normalizeHarmony(feature)
            for (k in 0 until 12) {
                fading[k] = max(fading[k] * 0.8f, onsets[t][k] * scale)
                feature[12 + k] = fading[k]
            }
        }
    }
}

/** Scales the harmony to length 1; silence becomes an even mix that resembles nothing in particular. */
private fun normalizeHarmony(feature: FloatArray) {
    var square = 0f
    for (k in 0 until 12) square += feature[k] * feature[k]
    val length = sqrt(square)
    for (k in 0 until 12) feature[k] = if (length < 0.05f) 0.28867513f else feature[k] / length
}

/** How far the recording is from 440 Hz tuning, in semitones between -0.5 and 0.5. */
private fun tuning(spectra: Array<FloatArray?>): Double {
    var x = 0.0
    var y = 0.0
    for (t in spectra.indices step 5) {
        val spectrum = spectra[t]!!
        for (bin in 24 until 280) {
            val here = spectrum[bin]
            if (here <= spectrum[bin - 1] || here <= spectrum[bin + 1] || here < 1e-6f) continue
            val left = ln(spectrum[bin - 1] + 1e-9f)
            val right = ln(spectrum[bin + 1] + 1e-9f)
            val offset = 0.5 * (left - right) / (left - 2 * ln(here) + right)
            if (abs(offset) > 0.5) continue
            val pitch = 12 * log2((bin + offset) * RATE / WINDOW / 440)
            x += here * cos(2 * PI * pitch)
            y += here * sin(2 * PI * pitch)
        }
    }
    return kotlin.math.atan2(y, x) / (2 * PI)
}

/** Fourier transform of [size] samples, a power of two. Safe to use from several threads. */
private class Fft(private val size: Int) {
    private val window = FloatArray(size) { (0.5 - 0.5 * cos(2 * PI * it / size)).toFloat() }
    private val cosines = FloatArray(size / 2) { cos(2 * PI * it / size).toFloat() }
    private val sines = FloatArray(size / 2) { -sin(2 * PI * it / size).toFloat() }
    private val bits = size.countTrailingZeroBits()

    fun magnitudes(samples: ShortArray, start: Int): FloatArray {
        val re = FloatArray(size)
        val im = FloatArray(size)
        for (i in 0 until size) {
            val at = start + i
            if (at in samples.indices) re[Integer.reverse(i) ushr (32 - bits)] = samples[at] / 32768f * window[i]
        }
        var half = 1
        while (half < size) {
            val stride = size / (2 * half)
            for (block in 0 until size step 2 * half) for (k in 0 until half) {
                val p = block + k
                val q = p + half
                val wr = cosines[k * stride]
                val wi = sines[k * stride]
                val r = re[q] * wr - im[q] * wi
                val i = re[q] * wi + im[q] * wr
                re[q] = re[p] - r
                im[q] = im[p] - i
                re[p] += r
                im[p] += i
            }
            half *= 2
        }
        return FloatArray(size / 2) { sqrt(re[it] * re[it] + im[it] * im[it]) }
    }
}
