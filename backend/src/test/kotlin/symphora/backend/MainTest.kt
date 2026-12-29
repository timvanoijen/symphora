package symphora.backend

import kotlin.test.Test
import kotlin.test.assertEquals

class MainTest {
    @Test
    fun `greeting names the backend`() {
        assertEquals("Symphora backend", greeting())
    }
}
