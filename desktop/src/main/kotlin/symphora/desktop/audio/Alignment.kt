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

/** Extra cost of waiting in one performance, so that the path does not wander during held notes. */
private const val WAITING = 0.1f

/** The MIDI pitches between 60 and 5000 Hz, for any tuning. */
private const val LOWEST_PITCH = 34
private const val PITCHES = 79

/** What is compared, every 20 ms: the [harmony] that sounds (length 1) and the [onsets] of notes. */
private class Features(val harmony: List<FloatArray>, val onsets: List<FloatArray>) {
    val size get() = harmony.size
}

/** A part of a recording, prepared for alignment. */
class Listened(samples: ShortArray, val range: ClosedRange<Double>) {
    private val pitches = pitchLoudness(samples, range)

    /** Every pitch on its own: the most precise. */
    private val byPitch = features(pitches, PITCHES) { it }

    /** Octaves folded together: a second opinion, which makes different mistakes. */
    private val byPitchClass = features(pitches, 12) { (it + LOWEST_PITCH) % 12 }

    /** When notes clearly begin, in seconds of the recording. */
    fun noteStarts(): List<Double> {
        val level = byPitch.onsets.map { it.sum() }
        fun rise(t: Int) = level[t] - level[t - 2]
        return (6 until level.size - 5)
            .filter { t -> rise(t) > 0.5 && (t - 4..t + 4).all { rise(it) <= rise(t) } }
            .map { range.start + it * SECONDS_PER_FRAME }
    }

    /**
     * Finds which moments of two performances of the same music correspond, when their ranges do.
     * Dynamic time warping, first roughly over everything, then every 20 ms close to the rough path.
     */
    fun align(other: Listened, secondOpinion: Boolean = false): TimeMap {
        val x = if (secondOpinion) byPitchClass else byPitch
        val y = if (secondOpinion) other.byPitchClass else other.byPitch
        val ends = listOf(range.start to other.range.start, range.endInclusive to other.range.endInclusive)
        if (x.size < 3 || y.size < 3) return TimeMap(ends)

        // One moment of the other for every frame of this, smoothed a little because steps are whole frames.
        val matched = match(x, y)
        val points = mutableListOf(ends[0])
        for (i in 1 until x.size - 1) {
            val reach = minOf(2, i, x.size - 1 - i)
            val frame = (i - reach..i + reach).sumOf { matched[it] } / (2 * reach + 1)
            val point = range.start + i * SECONDS_PER_FRAME to other.range.start + frame * SECONDS_PER_FRAME
            val fits = point.second > points.last().second + 1e-6 && point.second < ends[1].second - 1e-6
            if (fits && point.first < ends[1].first - 1e-6) points += point
        }
        return TimeMap(points + ends[1])
    }
}

/** An estimated [time], and how many seconds different ways of estimating it disagree. */
class Estimate(val time: Double, val doubt: Double)

/**
 * Estimates when the moments [times] of [from] are heard in [to]. [others] are more performances of
 * the same music: each gives an independent route from one to the other.
 */
fun estimate(times: List<Double>, from: Listened, to: Listened, others: Sequence<Listened>): List<Estimate> {
    val direct = from.align(to)
    val secondOpinion = from.align(to, secondOpinion = true)
    val routes = others.map { from.align(it) to it.align(to) }.toList()
    return times.map { time ->
        val answer = direct(time)
        combine(answer, secondOpinion(time), routes.map { (there, back) -> back(there(time)) })
    }
}

/** The same as [estimate], for every one of the [others] at once. */
fun estimateAll(times: List<Double>, from: Listened, others: List<Listened>): List<List<Estimate>> {
    val pairs = others.indices.flatMap { a -> others.indices.filter { it != a }.map { b -> a to b } }
    val direct = parallel(others) { from.align(it) }
    val secondOpinion = parallel(others) { from.align(it, secondOpinion = true) }
    val between = pairs.zip(parallel(pairs) { (a, b) -> others[a].align(others[b]) }).toMap()
    return others.indices.map { to ->
        times.map { time ->
            val routes = others.indices.filter { it != to }.map { via -> between.getValue(via to to)(direct[via](time)) }
            combine(direct[to](time), secondOpinion[to](time), routes)
        }
    }
}

private fun <T, R> parallel(items: List<T>, action: (T) -> R): List<R> = items.parallelStream().map(action).toList()

/** With two or more routes, takes the middle answer and lets one route be wrong without raising doubt. */
internal fun combine(direct: Double, secondOpinion: Double, routes: List<Double>): Estimate {
    val opinion = abs(direct - secondOpinion)
    if (routes.isEmpty()) return Estimate(direct, opinion)
    if (routes.size == 1) return Estimate(direct, max(opinion, abs(direct - routes[0])))
    val answers = (routes + direct).sorted()
    val middle = (answers[(answers.size - 1) / 2] + answers[answers.size / 2]) / 2
    val distances = answers.map { abs(it - middle) }.sorted()
    return Estimate(middle, max(opinion, distances[distances.size - 2]))
}

/** For every frame of [x], the frame of [y] that corresponds, on average where there are several. */
private fun match(x: Features, y: Features): DoubleArray {
    val factor = max(10, max(x.size, y.size) / MAX_ROUGH_FRAMES + 1)
    val roughX = average(x, factor)
    val roughY = average(y, factor)
    val low = IntArray(x.size) { Int.MAX_VALUE }
    val high = IntArray(x.size)
    for ((i, j) in warp(roughX, roughY, IntArray(roughX.size), IntArray(roughX.size) { roughY.size - 1 })) {
        for (row in i * factor until min((i + 1) * factor, x.size)) {
            low[row] = min(low[row], max(0, j * factor - BAND))
            high[row] = max(high[row], min(y.size - 1, (j + 1) * factor + BAND))
        }
    }
    val sums = DoubleArray(x.size)
    val counts = IntArray(x.size)
    for ((i, j) in warp(x, y, low, high)) {
        sums[i] += j.toDouble()
        counts[i]++
    }
    return DoubleArray(x.size) { sums[it] / counts[it] }
}

/** The cheapest path from corner to corner, with row i restricted to columns low[i]..high[i]. */
private fun warp(x: Features, y: Features, low: IntArray, high: IntArray): List<Pair<Int, Int>> {
    val steps = Array(x.size) { ByteArray(high[it] - low[it] + 1) }
    var above = FloatArray(0)
    for (i in 0 until x.size) {
        val row = FloatArray(steps[i].size)
        for (j in low[i]..high[i]) {
            val cost = distance(x, i, y, j)
            fun aboveAt(column: Int) =
                if (i > 0 && column in low[i - 1]..high[i - 1]) above[column - low[i - 1]] else Float.POSITIVE_INFINITY
            // A diagonal step advances both performances, so it costs more than a single one, but
            // less than two.
            var best = if (i == 0 && j == 0) cost else aboveAt(j - 1) + 2 * cost
            var step = DIAGONAL
            val vertical = aboveAt(j) + 1.5f * cost + WAITING
            if (vertical < best) {
                best = vertical
                step = VERTICAL
            }
            val horizontal = if (j > low[i]) row[j - 1 - low[i]] + 1.5f * cost + WAITING else Float.POSITIVE_INFINITY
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

/** Nearly 0 for the same sound: difference in harmony plus difference in onsets. */
private fun distance(x: Features, i: Int, y: Features, j: Int): Float {
    val harmonyX = x.harmony[i]
    val harmonyY = y.harmony[j]
    val onsetsX = x.onsets[i]
    val onsetsY = y.onsets[j]
    var harmony = 1f
    var onsets = 0f
    for (k in harmonyX.indices) {
        harmony -= harmonyX[k] * harmonyY[k]
        val difference = onsetsX[k] - onsetsY[k]
        onsets += difference * difference
    }
    return harmony + sqrt(onsets) + 1e-4f
}

private fun average(features: Features, factor: Int): Features {
    fun averages(frames: List<FloatArray>) = frames.chunked(factor) { part ->
        FloatArray(part[0].size).also { sum -> for (frame in part) for (k in sum.indices) sum[k] += frame[k] / part.size }
    }
    return Features(averages(features.harmony).onEach(::normalize), averages(features.onsets))
}

/** Loudness of every pitch, every 20 ms, on a logarithmic scale and corrected for tuning. */
private fun pitchLoudness(samples: ShortArray, range: ClosedRange<Double>): List<FloatArray> {
    val count = ((range.endInclusive - range.start) / SECONDS_PER_FRAME).toInt() + 1
    val first = (range.start * RATE).roundToInt()
    val fft = Fft(WINDOW)
    val spectra = arrayOfNulls<FloatArray>(count)
    IntStream.range(0, count).parallel().forEach { spectra[it] = fft.magnitudes(samples, first + it * HOP - WINDOW / 2) }
    val tuning = tuning(spectra)
    val pitchOf = IntArray(WINDOW / 2) { bin ->
        val frequency = bin * RATE.toDouble() / WINDOW
        if (frequency < 60 || frequency > 5000) -1
        else (69 + 12 * log2(frequency / 440) - tuning).roundToInt() - LOWEST_PITCH
    }
    val pitches = spectra.map { spectrum ->
        FloatArray(PITCHES).also { energy ->
            for (bin in pitchOf.indices) if (pitchOf[bin] >= 0) energy[pitchOf[bin]] += spectrum!![bin] * spectrum[bin]
        }
    }
    val loudest = pitches.maxOf { it.max() }.coerceAtLeast(1e-9f)
    for (energy in pitches) for (p in energy.indices) energy[p] = ln(1 + 1000 * sqrt(energy[p] / loudest))
    return pitches
}

/** Sorts the pitches into [size] groups. Onsets fade out over about 0.2 s. */
private fun features(pitches: List<FloatArray>, size: Int, groupOf: (Int) -> Int): Features {
    val groups = IntArray(PITCHES, groupOf)
    val rises = List(pitches.size) { t ->
        FloatArray(size).also { rise ->
            if (t > 0) for (p in groups.indices) rise[groups[p]] += max(0f, pitches[t][p] - pitches[max(0, t - 2)][p])
        }
    }
    // Relative to the strongest onset within a second, so that soft passages count too.
    val strength = rises.map { rise -> sqrt(rise.sumOf { it.toDouble() * it }).toFloat() }
    val typical = strength.average().toFloat().coerceAtLeast(1e-6f)
    val fading = FloatArray(size)
    val onsets = List(pitches.size) { t ->
        val local = (max(0, t - 50)..min(pitches.size - 1, t + 50)).maxOf { strength[it] }
        val scale = 1 / max(local, 0.5f * typical)
        for (k in fading.indices) fading[k] = max(fading[k] * 0.8f, rises[t][k] * scale)
        fading.copyOf()
    }
    val harmony = pitches.map { loudness ->
        FloatArray(size).also { sum ->
            for (p in groups.indices) sum[groups[p]] += loudness[p]
            normalize(sum)
        }
    }
    return Features(harmony, onsets)
}

/** Scales to length 1; silence becomes an even mix that resembles nothing in particular. */
private fun normalize(harmony: FloatArray) {
    val length = sqrt(harmony.sumOf { it.toDouble() * it }).toFloat()
    for (k in harmony.indices) harmony[k] = if (length < 0.05f) 1 / sqrt(harmony.size.toFloat()) else harmony[k] / length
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
internal class Fft(private val size: Int) {
    private val window = FloatArray(size) { (0.5 - 0.5 * cos(2 * PI * it / size)).toFloat() }
    private val cosines = FloatArray(size / 2) { cos(2 * PI * it / size).toFloat() }
    private val sines = FloatArray(size / 2) { -sin(2 * PI * it / size).toFloat() }
    private val bits = size.countTrailingZeroBits()

    /** Transforms complex numbers in place. */
    fun transform(re: FloatArray, im: FloatArray) {
        for (i in 0 until size) {
            val j = Integer.reverse(i) ushr (32 - bits)
            if (j > i) {
                re[i] = re[j].also { re[j] = re[i] }
                im[i] = im[j].also { im[j] = im[i] }
            }
        }
        combine(re, im)
    }

    fun magnitudes(samples: ShortArray, start: Int): FloatArray {
        val re = FloatArray(size)
        val im = FloatArray(size)
        for (i in 0 until size) {
            val at = start + i
            if (at in samples.indices) re[Integer.reverse(i) ushr (32 - bits)] = samples[at] / 32768f * window[i]
        }
        combine(re, im)
        return FloatArray(size / 2) { sqrt(re[it] * re[it] + im[it] * im[it]) }
    }

    /** The transform of numbers that are already in bit-reversed order. */
    private fun combine(re: FloatArray, im: FloatArray) {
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
    }
}
