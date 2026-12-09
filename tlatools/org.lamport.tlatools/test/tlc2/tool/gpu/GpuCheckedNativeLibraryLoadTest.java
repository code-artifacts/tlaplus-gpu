package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.List;

import org.junit.Assume;
import org.junit.Test;

/** Check the unified JNI boundary in an isolated JVM. */
public class GpuCheckedNativeLibraryLoadTest {
    @Test
    public void loadsOnlyTheSelectedLibraryAndResolvesItsStatsApi() throws Exception {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.native.load=true",
                Boolean.getBoolean("tlc.gpu.checked.test.native.load"));
        GpuCheckedSemanticRuntime.reset();
        assertEquals(12, GPUCheckedKernel.genericFrontierStats().length);
        assertEquals(14, GPUCheckedKernel.genericFrontierTransferStats().length);
        final List<String> maps = Files.readAllLines(Paths.get("/proc/self/maps"),
                StandardCharsets.US_ASCII);
        assertTrue(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu_checked_semantic.so")));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu_checked_host.so")));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu_checked.so")));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu.so")));
    }
}
