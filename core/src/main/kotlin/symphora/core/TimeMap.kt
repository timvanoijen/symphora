package symphora.core

/**
 * Converts seconds in one performance to seconds in another: linear between the given points,
 * and at equal speed before the first and after the last. Without points it is the identity.
 */
class TimeMap(points: List<Pair<Double, Double>>) {
    private val from = DoubleArray(points.size) { points[it].first }
    private val to = DoubleArray(points.size) { points[it].second }

    init {
        for (i in 1 until points.size) {
            require(from[i] > from[i - 1] && to[i] > to[i - 1]) { "Points must increase on both sides" }
        }
    }

    operator fun invoke(time: Double): Double {
        if (from.isEmpty()) return time
        if (time <= from.first()) return to.first() + (time - from.first())
        if (time >= from.last()) return to.last() + (time - from.last())
        val next = from.binarySearch(time).let { if (it >= 0) it + 1 else -it - 1 }
        val fraction = (time - from[next - 1]) / (from[next] - from[next - 1])
        return to[next - 1] + fraction * (to[next] - to[next - 1])
    }

    fun inverse() = TimeMap(to.zip(from))
}
