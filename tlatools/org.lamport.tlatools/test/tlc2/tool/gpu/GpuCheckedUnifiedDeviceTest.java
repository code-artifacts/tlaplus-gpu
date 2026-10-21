package tlc2.tool.gpu;

import static org.junit.Assert.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Map;

import org.junit.After;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.output.EC;
import tlc2.tool.StateVec;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.FP64;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** End-to-end canonical identity/check-placement tests for an NVIDIA test host. */
public class GpuCheckedUnifiedDeviceTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();
    private final Map<String, String> previous = new HashMap<>();
    private String userDir;
    private LiveCheck live;
    private boolean enabled;

    @Before public void configure() {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.device=true",
                Boolean.getBoolean("tlc.gpu.checked.test.device"));
        enabled = true;
        userDir = ToolIO.getUserDir();
        GpuCheckedSemanticRuntime.reset();
        set(GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-auto");
        set(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "unified");
        set("tlc.gpu.generic.frontier", "gpu-segmented");
        set("tlc.gpu.generic.max.states", "1024");
        set("tlc.gpu.generic.hash.capacity", "8192");
        set("tlc.gpu.generic.heap.extra.words", "1048576");
        set("tlc.gpu.generic.frontier.segment.max.states", "1024");
        set("tlc.gpu.generic.gpu.segment.accepted.max.states", "4096");
        set("tlc.gpu.generic.gpu.segment.output.max.states", "1024");
        set("tlc.gpu.generic.gpu.segment.output.heap.words", "1048576");
        set("tlc.gpu.generic.gpu.segment.share.capacity", "4096");
        set("tlc.gpu.checked.live.direct", "true");
        set("tlc.gpu.checked.live.labels", "auto");
        set("tlc.gpu.checked.live.scc", "cpu");
        FP64.Init(80);
    }

    @After public void restore() throws Exception {
        if (!enabled) return;
        try {
            if (live != null) live.close();
        } finally {
            GpuCheckedSemanticRuntime.reset();
            GpuCheckedNativeBackend.select(false);
            for (Map.Entry<String, String> property : previous.entrySet()) {
                if (property.getValue() == null) System.clearProperty(property.getKey());
                else System.setProperty(property.getKey(), property.getValue());
            }
            ToolIO.setUserDir(userDir);
        }
    }

    @Test public void mixedChecksAndSymmetricInitialStatesShareOneVisited() throws Exception {
        initialize("GGpuUnifiedSmall", false);
        assertEquals("CHECKED_AUTO_UNIFIED", GpuCheckedAutoFrontier.backendName());
        assertTrue(GpuCheckedSemanticRuntime.isUnified());
        assertEquals(1L, GpuCheckedAutoFrontier.stats()[2]);
        assertEquals(1, GpuCheckedAutoFrontier.step());
        assertEquals(1, GpuCheckedAutoFrontier.step());
        // This terminal layer has host action checks but no real edges.
        assertEquals(0, GpuCheckedAutoFrontier.step());
        assertEquals(3L, GpuCheckedAutoFrontier.stats()[1]);
        assertFalse(Files.readAllLines(Paths.get("/proc/self/maps")).stream()
                .anyMatch(line -> line.contains("/libtlc_gpu_checked_host.so")));
    }

    @Test public void cpuLabelsAndCpuSccConsumeTheCanonicalGraph() throws Exception {
        final FastTool tool = initialize("GGpuUnifiedHostLive", true);
        exhaust();
        assertEquals(EC.TLC_TEMPORAL_PROPERTY_VIOLATED, live.finalCheck(tool));
        assertTrue(GpuCheckedSemanticRuntime.isUnified());
    }

    @Test public void mixedHostActionAndLiveChecksIncludeSyntheticStuttering() throws Exception {
        final FastTool tool = initialize("GGpuUnifiedLive", true);
        exhaust();
        assertEquals(EC.TLC_TEMPORAL_PROPERTY_VIOLATED, live.finalCheck(tool));
    }

    @Test public void hostInvariantFailureDoesNotCommitTheFailingLayer() throws Exception {
        initialize("GGpuUnifiedHostReject", false);
        assertEquals(1, GpuCheckedAutoFrontier.step());
        final long depth = GpuCheckedAutoFrontier.stats()[3];
        try {
            GpuCheckedAutoFrontier.step();
            fail("host invariant was omitted");
        } catch (GpuTlaCheckedFrontier.InvariantViolationException expected) {
            assertEquals(0, expected.invariantOrdinal());
            assertEquals(depth, GpuCheckedAutoFrontier.stats()[3]);
            assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
        }
    }

    @Test public void gpuInvariantFailureDoesNotFallBackToHost() throws Exception {
        initialize("GGpuUnifiedDeviceReject", false);
        assertEquals(1, GpuCheckedAutoFrontier.step());
        try {
            GpuCheckedAutoFrontier.step();
            fail("GPU invariant was omitted");
        } catch (RuntimeException expected) {
            assertTrue(expected.getMessage(), expected.getMessage().contains("invariant"));
            assertTrue(GpuCheckedNativeBackend.usesSemanticLibrary());
            assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
        }
    }

    private FastTool initialize(final String config, final boolean liveness) throws Exception {
        final Path repo = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        ToolIO.setUserDir(repo.resolve("gpu_generic_tests").toString());
        final FastTool tool = new FastTool("", "GGpuUnifiedSmall", config,
                new SimpleFilenameToStream(new String[] { repo.resolve("gpu_generic_tests").toString() }),
                Tool.Mode.MC);
        final StateVec initial = tool.getInitStates();
        assertEquals(2, initial.size());
        if (liveness) live = new LiveCheck(tool, temporary.getRoot().getAbsolutePath(),
                new DummyBucketStatistics());
        GpuCheckedAutoFrontier.init(1024, initial.first().getVars().length, tool,
                GpuCheckedExecutionPlan.select(tool, initial.size(), false, liveness), null, live);
        for (int index = 0; index < initial.size(); index++) {
            GpuCheckedAutoFrontier.appendInitial(initial.elementAt(index));
        }
        GpuCheckedAutoFrontier.finishInitial();
        return tool;
    }

    private void exhaust() {
        for (int layer = 0; layer < 4; layer++) {
            if (GpuCheckedAutoFrontier.step() == 0) return;
        }
        fail("bounded fixture did not terminate");
    }

    private void set(final String name, final String value) {
        previous.putIfAbsent(name, System.getProperty(name));
        System.setProperty(name, value);
    }
}
