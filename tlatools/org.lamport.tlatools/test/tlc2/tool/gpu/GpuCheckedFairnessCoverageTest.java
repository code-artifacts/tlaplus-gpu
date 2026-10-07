package tlc2.tool.gpu;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.After;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.statistics.DummyBucketStatistics;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCheckedFairnessCoverageTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();
    private final String userDir = ToolIO.getUserDir();

    @After public void restoreUserDir() {
        ToolIO.setUserDir(userDir);
    }

    @Test public void coversGuardedInstancesOfAStaticExistentialNext() throws Exception {
        assertCompact("CoveredSpec", "Recurrent");
    }

    @Test public void coversEveryAlternativeOfAFairActionUnion() throws Exception {
        assertCompact("UnionSpec", "Recurrent");
    }

    @Test public void rejectsActionsOutsideNext() throws Exception {
        assertFallback("OutsideSpec");
    }

    @Test public void rejectsAUnionWithAnUncoveredAlternative() throws Exception {
        assertFallback("MixedUnionSpec");
    }

    @Test public void doesNotDiscardANextGuard() throws Exception {
        assertFallback("GuardedSpec");
    }

    @Test public void respectsActualOperatorArgumentBindings() throws Exception {
        assertFallback("DifferentBindingSpec");
    }

    @Test public void lowersChangedSubscriptExistenceForTableauStateLabels() throws Exception {
        final GpuCheckedTlaSuccessorIR ir = compile("DiamondSpec",
                "DiamondDisabled WholeChangedEnabled");
        assertTrue(ir.supportsCompactLiveness());
        boolean hasRelation = false;
        for (int kind : ir.livenessStateLabelKinds()) {
            hasRelation |= kind == 1 || kind == 2;
        }
        assertTrue("ENABLED <<A>>_v must keep its non-stuttering relation filter", hasRelation);
    }

    private void assertCompact(final String spec, final String property) throws Exception {
        final GpuCheckedTlaSuccessorIR ir = compile(spec, property);
        assertTrue(ir.hasGpuLivenessActionLabels());
        assertTrue(ir.livenessWeakFairMask() != 0L);
        assertTrue(ir.supportsCompactLiveness());
    }

    private void assertFallback(final String spec) throws Exception {
        final GpuCheckedTlaSuccessorIR ir = compile(spec, "Recurrent");
        assertFalse("an unproved fairness subrelation must retain host checking",
                ir.hasGpuLivenessActionLabels());
        assertFalse(ir.supportsCompactLiveness());
    }

    private GpuCheckedTlaSuccessorIR compile(final String spec, final String property) throws Exception {
        final Path repository = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        final Path model = repository.resolve("gpu_generic_tests");
        final Path config = temporary.newFile(spec + ".cfg").toPath();
        Files.write(config, ("SPECIFICATION " + spec + "\nPROPERTY " + property + "\n")
                .getBytes(StandardCharsets.US_ASCII));
        ToolIO.setUserDir(temporary.getRoot().getAbsolutePath());
        final FastTool tool = new FastTool("", "GGpuFairnessLabelsSmall", spec,
                new SimpleFilenameToStream(new String[] {
                    model.toString(), temporary.getRoot().getAbsolutePath(), repository.toString()
                }), Tool.Mode.MC);
        final LiveCheck live = new LiveCheck(tool,
                temporary.newFolder(spec + "-live").toString(), new DummyBucketStatistics());
        try {
            return GpuCheckedTlaSuccessorCompiler.compileActions(tool,
                    tool.getInitStates().first(), tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), live);
        } finally {
            live.close();
        }
    }
}
