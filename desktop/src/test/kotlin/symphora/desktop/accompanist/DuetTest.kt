package symphora.desktop.accompanist

import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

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
    fun `a waiting orchestra fades out and stays where it is`() {
        val pursuit = Pursuit(0.0)
        for (i in 0 until 40) pursuit.next(decision(i * hop, i * hop, 1.0), (i * hop * 1e9).toLong(), 0.0, hop)
        assertEquals(1f, pursuit.volume)
        val stop = decision(40 * hop, 40 * hop, 0.0)
        for (i in 40 until 90) pursuit.next(stop, (i * hop * 1e9).toLong(), 0.09, hop)
        assertEquals(0f, pursuit.volume)
        assertTrue(abs(pursuit.position - 40 * hop) < 0.05)
    }

    @Test
    fun `far away is reached with a jump`() {
        val pursuit = Pursuit(0.0)
        pursuit.next(decision(0.0, 30.0, 1.0), 0, 0.0, hop)
        assertEquals(30.0, pursuit.position, 0.01)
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
