package tlc2.tool.gpu;

import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import org.junit.Test;

public class GpuCsrEdgePipelineTest {
    @Test
    public void acceptsNativeV3FairnessPacketAndPreviousV2Packet() {
        GpuCsrEdgePipeline.validateHeader(nativePacket(2));
        GpuCsrEdgePipeline.validateHeader(nativePacket(3));
    }

    @Test
    public void rejectsUnknownProtocolVersionsWithTheSupportedRange() {
        for (int version : new int[] { 1, 5 }) {
            final ByteBuffer packet = nativePacket(3);
            packet.putLong(8, version);
            final String error = rejected(packet);
            assertTrue(error.contains("version=" + version));
            assertTrue(error.contains("supported=2..3"));
        }
    }

    @Test
    public void rejectsWideHostPacketsAtTheSingleWordNativeRing() {
        final ByteBuffer packet = nativePacket(3);
        packet.putLong(8, 4);
        final String error = rejected(packet);
        assertTrue(error.contains("multiword CSR v4"));
        assertTrue(error.contains("host canonical-ID ingestion"));
    }

    @Test
    public void rejectsDamagedMagicRatherThanAcceptingAnyVersionThreePacket() {
        final ByteBuffer packet = nativePacket(3);
        packet.putLong(0, 0L);
        assertTrue(rejected(packet).contains("magic=0x0"));
    }

    @Test
    public void rejectsTruncatedPacketsBeforeReadingHeaderFields() {
        assertTrue(rejected(ByteBuffer.allocateDirect(127))
                .contains("truncated header"));
    }

    @Test
    public void rejectsMismatchedNativeBufferCapacity() {
        final ByteBuffer packet = nativePacket(3);
        packet.putLong(112, packet.capacity() + 8L);
        assertTrue(rejected(packet).contains("invalid dimensions"));
    }

    private static String rejected(final ByteBuffer packet) {
        try {
            GpuCsrEdgePipeline.validateHeader(packet);
            fail("expected an invalid native CSR packet to be rejected");
            return "";
        } catch (IllegalStateException expected) {
            return expected.getMessage();
        }
    }

    // One native source row with implicit stuttering and no ordinary edges.
    // Literal wire versions ensure the v3 callback is tested independently of
    // an inlined VERSION constant from the compiled production class.
    private static ByteBuffer nativePacket(final int version) {
        final int bytes = version == 3 ? 184 : 176;
        final ByteBuffer packet = ByteBuffer.allocateDirect(bytes)
                .order(ByteOrder.nativeOrder());
        final long[] header = {
            0x4750554353523031L, version, 0, 0, 1, 0,
            128, 136, 144, 152, 160,
            version == 3 ? 176 : 164,
            version == 3 ? 184 : 172,
            version == 3 ? 184 : 176,
            bytes, version == 3 ? 168 : 0
        };
        for (int word = 0; word < header.length; word++) {
            packet.putLong(word * Long.BYTES, header[word]);
        }
        packet.putLong(128, 101L);
        packet.putInt(136, 17);
        packet.put(160, (byte) 1);
        if (version == 3) packet.putLong(168, 1L);
        return packet;
    }
}
