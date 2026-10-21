package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;

import org.junit.Assume;
import org.junit.Test;

/** Exercises the same-JVM dual-library boundary without initializing CUDA. */
public class GpuCheckedNativeFallbackLoadTest {
    @Test
    public void initializationFallbackUsesHostEvenAfterSemanticWasLoaded() {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.native.load=true",
                Boolean.getBoolean("tlc.gpu.checked.test.native.load"));
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedNativeBackend.select(true);
        assertEquals(12, GpuCheckedNativeBackend.genericFrontierStats().length);
        // Zero dimensions enter native cleanup without allocating GPU memory.
        GpuCheckedNativeBackend.genericFrontierInit(0, 0, 0, 0, 0, false,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0,
                0L, null, null, false, false, false, false);
        GpuCheckedSemanticRuntime.fallback("initialization failure");
        GpuCheckedNativeBackend.select(false);
        assertFalse(GpuCheckedNativeBackend.usesSemanticLibrary());
        assertEquals(12, GpuCheckedNativeBackend.genericFrontierStats().length);
        assertEquals(14, GpuCheckedNativeBackend.genericFrontierTransferStats().length);
        GpuCheckedSemanticRuntime.reset();
    }
}
