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

/** Run host and semantic modes in separate JVMs; no CUDA device is required. */
public class GpuCheckedNativeLibraryLoadTest {
    @Test
    public void loadsOnlyTheSelectedLibraryAndResolvesItsStatsApi() throws Exception {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.native.load=true",
                Boolean.getBoolean("tlc.gpu.checked.test.native.load"));
        final boolean semantic = GpuCheckedExecutionPlan.isGpuSemanticBackendRequested();
        GpuCheckedSemanticRuntime.reset();
        GpuCheckedNativeBackend.select(semantic);
        assertEquals(12, GpuCheckedNativeBackend.genericFrontierStats().length);
        assertEquals(14, GpuCheckedNativeBackend.genericFrontierTransferStats().length);
        final List<String> maps = Files.readAllLines(Paths.get("/proc/self/maps"),
                StandardCharsets.US_ASCII);
        final String ownLibrary = "lib" + GpuCheckedNativeBackend.libraryName() + ".so";
        final String otherLibrary = semantic
                ? "libtlc_gpu_checked_host.so" : "libtlc_gpu_checked_semantic.so";
        assertTrue(maps.stream().anyMatch(line -> line.contains("/" + ownLibrary)));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/" + otherLibrary)));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu_checked.so")));
        assertFalse(maps.stream().anyMatch(line -> line.contains("/libtlc_gpu.so")));
    }
}
