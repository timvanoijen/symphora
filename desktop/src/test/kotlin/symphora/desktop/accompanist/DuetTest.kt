package symphora.desktop.accompanist

import java.io.File
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import symphora.desktop.audio.Stretcher

class DuetTest {
    private val hop = 1024.0 / 44100
    private fun decision(at: Double, position: Double, speed: Double) = Decision((at * 1e9).toLong(), position, speed, "following", position, 1.0, -20.0)

    @Test
    fun `the orchestra is heard on time although decisions are late`() {
        val pursuit = Pursuit(10.0)
        var now = 0.0
        while (now < 10) {
            // The soloist plays at 1.2 times the speed; the latest decision is 60 to 110 ms old.
            val known = ((now - 0.06) / 0.05).toInt() * 0.05
            pursuit.next(if (known <= 0) null else decision(known, 10 + 1.2 * known, 1.2), (now * 1e9).toLong(), 0.09, hop)
            now += hop
        }
        // What is written now is heard 0.09 s later.
        assertTrue(abs(pursuit.position - (10 + 1.2 * (now + 0.09))) < 0.03, "${pursuit.position}")
    }

    @Test
    fun `a waiting orchestra holds its notes and does not burst out when the soloist enters`() {
        val pursuit = Pursuit(0.0)
        for (i in 0 until 40) pursuit.next(decision(i * hop, i * hop, 1.0), (i * hop * 1e9).toLong(), 0.0, hop)
        assertEquals(1f, pursuit.volume)
        val stop = decision(40 * hop, 40 * hop, 0.0)
        for (i in 40 until 83) pursuit.next(stop, (i * hop * 1e9).toLong(), 0.09, hop)
        assertEquals(0.75f, pursuit.volume, 0.02f)
        for (i in 83 until 240) pursuit.next(stop, (i * hop * 1e9).toLong(), 0.09, hop)
        assertEquals(0f, pursuit.volume)
        assertTrue(abs(pursuit.position - 40 * hop) < 0.05)
        for (i in 240 until 261) pursuit.next(decision(i * hop, (i - 200) * hop, 1.0), (i * hop * 1e9).toLong(), 0.0, hop)
        assertEquals(0.33f, pursuit.volume, 0.03f)
    }

    @Test
    fun `far away is reached with a jump`() {
        val pursuit = Pursuit(0.0)
        pursuit.next(decision(0.0, 30.0, 1.0), 0, 0.0, hop)
        assertEquals(30.0, pursuit.position, 0.01)
    }

    @Test
    fun `the orchestra can be tuned without changing its speed`() {
        val rate = 44100
        // A tone of 440 Hz that begins after one second.
        val sound = ShortArray(3 * rate) { if (it < rate) 0 else (10000 * sin(2 * PI * 440 * it / rate)).toInt().toShort() }
        val stretcher = Stretcher(sound)
        val pitch = 2.0.pow(31.0 / 1200)
        val block = FloatArray(Stretcher.HOP)
        val heard = ArrayList<Float>()
        while (heard.size < 5 * rate / 2) {
            stretcher.next(heard.size.toDouble() / rate, block, pitch)
            heard += block.toList()
        }
        assertEquals(1.0, heard.indexOfFirst { abs(it) > 0.1f }.toDouble() / rate, 0.03)
        // Counting periods in one second.
        val periods = (5 * rate / 4 until 9 * rate / 4).count { heard[it] < 0 && heard[it + 1] >= 0 }
        assertEquals(440 * pitch, periods.toDouble(), 2.0)
    }

    @Test
    fun `stereo input becomes mono`() {
        fun bytes(vararg samples: Int) = samples.flatMap { listOf(it.toByte(), (it shr 8).toByte()) }.toByteArray()
        assertContentEquals(bytes(200, -300), toMono(bytes(100, 300, -1000, 400)))
    }

    @Test
    fun `names are free and only separated recordings count`() {
        val folder = Files.createTempDirectory("symphora").toFile()
        try {
            val files = ConcertFiles(folder)
            assertEquals("chopin-op-21", files.newName(File("Chopin op. 21.mp3")))
            files.of("chopin-op-21").mkdirs()
            assertEquals("chopin-op-21-2", files.newName(File("Chopin op. 21.mp3")))
            assertEquals(emptyList(), files.list())
            files.mix("chopin-op-21").createNewFile()
            assertEquals(listOf("chopin-op-21"), files.list())
            assertTrue(!files.isSeparated("chopin-op-21"))
        } finally {
            folder.deleteRecursively()
        }
    }
}
