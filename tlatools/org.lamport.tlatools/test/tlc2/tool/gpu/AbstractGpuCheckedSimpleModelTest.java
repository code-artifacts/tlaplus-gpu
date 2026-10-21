package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.junit.Test;

import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

public abstract class AbstractGpuCheckedSimpleModelTest {
    private final String modelDirectory;
    private final String module;
    private final String config;
    private final boolean multipleInitialStates;
    private final boolean legacyCompatible;

    AbstractGpuCheckedSimpleModelTest(final String modelDirectory,
            final String module, final String config,
            final boolean multipleInitialStates,
            final boolean legacyCompatible) {
        this.modelDirectory = modelDirectory;
        this.module = module;
        this.config = config;
        this.multipleInitialStates = multipleInitialStates;
        this.legacyCompatible = legacyCompatible;
    }

    @Test
    public final void compilesWithoutLoadingCuda() throws Exception {
        final Path repository = findRepositoryRoot();
        final Path probes = repository.resolve("gpu_support_probes");
        final Path models = repository.resolve(modelDirectory);
        ToolIO.setUserDir(probes.toString());
        final FastTool tool = new FastTool("", module, config,
                new SimpleFilenameToStream(new String[] {
                        models.toString(), probes.toString(), repository.toString()
                }), Tool.Mode.MC);
        final StateVec initialStates = tool.getInitStates();
        assertFalse("model has no initial state: " + module, initialStates.isEmpty());
        assertEquals("unexpected initial-state multiplicity for " + module,
                multipleInitialStates, initialStates.size() > 1);

        final TLCState prototype = initialStates.first();
        final CheckedValueEncoder.EncodedSemanticState encoded =
                CheckedValueEncoder.encodeSemanticState(prototype);
        for (int i = 0; i < initialStates.size(); i++) {
            final TLCState state = initialStates.elementAt(i);
            final CheckedValueEncoder.EncodedSemanticState encodedState =
                    CheckedValueEncoder.encodeSemanticState(state);
            assertArrayEquals("initial-state variable layout changed",
                    encoded.variableNames, encodedState.variableNames);
            final TLCState decoded = CheckedValueEncoder.decodeSemanticState(
                    encodedState, encodedState.heap, encodedState.roots, 0,
                    state.getLevel());
            assertEquals(state, decoded);
            assertEquals(state.fingerPrint(tool), decoded.fingerPrint(tool));
        }
        final TLCState depthDecoded = CheckedValueEncoder.decodeSemanticState(
                encoded, encoded.heap, encoded.roots, 0, 7);
        assertEquals(7, depthDecoded.getLevel());

        final GpuCheckedTlaSuccessorIR ir =
                GpuCheckedTlaSuccessorCompiler.compileActions(
                        tool, prototype, tool.getActions());
        assertTrue("empty checked IR for " + module, ir.branchTable().length > 0);
        assertEquals("unexpected IR mode for " + module,
                legacyCompatible, ir.isLegacyCompatible());
    }

    protected final GpuCheckedTlaSuccessorIR compileWithSemanticChecks(
            final String semanticConfig) throws Exception {
        return compileWithSemanticChecks(semanticConfig, false);
    }

    protected final GpuCheckedTlaSuccessorIR compileWithSemanticChecks(
            final String semanticConfig, final boolean semanticExtensions)
            throws Exception {
        final Path repository = findRepositoryRoot();
        final Path probes = repository.resolve("gpu_support_probes");
        final Path models = repository.resolve(modelDirectory);
        ToolIO.setUserDir(probes.toString());
        final FastTool tool = new FastTool("", module, semanticConfig,
                new SimpleFilenameToStream(new String[] {
                        models.toString(), probes.toString(),
                        repository.toString()
                }), Tool.Mode.MC);
        final TLCState prototype = tool.getInitStates().first();
        final LiveCheck liveCheck = new LiveCheck(tool,
                System.getProperty("java.io.tmpdir"),
                new DummyBucketStatistics());
        try {
            return GpuCheckedTlaSuccessorCompiler.compileActions(tool,
                    prototype, tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), liveCheck, semanticExtensions);
        } finally {
            liveCheck.close();
        }
    }

    protected static Path findRepositoryRoot() {
        Path path = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        while (path != null) {
            if (Files.isDirectory(path.resolve("experiment/simple"))
                    && Files.isDirectory(path.resolve("gpu_support_probes"))) {
                return path;
            }
            path = path.getParent();
        }
        throw new IllegalStateException("cannot locate repository root from "
                + System.getProperty("user.dir"));
    }
}
