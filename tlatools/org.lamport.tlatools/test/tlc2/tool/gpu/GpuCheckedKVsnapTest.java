package tlc2.tool.gpu;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

import org.junit.Test;

import tlc2.tool.StateVec;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Profile;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.tool.liveness.LiveCheck;
import tlc2.util.statistics.DummyBucketStatistics;
import tlc2.value.IMVPerm;
import tlc2.value.IValue;
import tlc2.value.impl.FcnRcdValue;
import tlc2.value.impl.ModelValue;
import tlc2.value.impl.RecordValue;
import tlc2.value.impl.SetEnumValue;
import tlc2.value.impl.StringValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import util.SimpleFilenameToStream;
import util.ToolIO;
import util.UniqueString;

public class GpuCheckedKVsnapTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedKVsnapTest() {
        super("experiment/simple/KVStore", "MCKVsnap", "MCKVsnap",
                false, false);
    }

    @Test
    public void compilesOriginalConfigWithoutEvaluatingOpsAsAConstant() throws Exception {
        final GpuCheckedTlaSuccessorIR ir = compileWithSemanticChecks("MCKVsnap");
        assertTrue(ir.branchTable().length > 0);
        assertArrayEquals("SnapshotIsolation must retain runtime host evaluation",
                new int[] { 0 }, ir.invariantOrdinals());
    }

    @Test
    public void setToSeqLoweringIsConfinedToTheGpuSemanticBackend()
            throws Exception {
        final GpuCheckedTlaSuccessorIR baseline =
                compileWithSemanticChecks("MCKVsnap", false);
        final GpuCheckedTlaSuccessorIR semantic =
                compileWithSemanticChecks("MCKVsnap", true);
        assertFalse(containsOpcode(baseline.exprProgram(),
                GpuCheckedTlaIR.OP_SET_TO_SEQ));
        assertTrue(containsOpcode(semantic.exprProgram(),
                GpuCheckedTlaIR.OP_SET_TO_SEQ));
    }

    @Test
    public void sameNamedOperatorCannotActivateAnUnrelatedSpecialization()
            throws Exception {
        final Path models = findRepositoryRoot().resolve("gpu_generic_tests");
        final String previousUserDir = ToolIO.getUserDir();
        ToolIO.setUserDir(models.toString());
        try {
            final FastTool tool = new FastTool("", "GGpuSemanticSpecializationGuard",
                    "GGpuSemanticSpecializationGuard",
                    new SimpleFilenameToStream(new String[] { models.toString() }), Tool.Mode.MC);
            final TLCState initial = tool.getInitStates().first();
            final GpuCheckedTlaSuccessorIR baseline = GpuCheckedTlaSuccessorCompiler
                    .compileActions(tool, initial, tool.getActions());
            assertFalse(containsOpcode(baseline.exprProgram(), GpuCheckedTlaIR.OP_SET_TO_SEQ));
            assertFalse(GpuCheckedSemanticSpecializations.isSetToSeq(tool,
                    tool.getSpecProcessor().getRootModule().getOpDef("SetToSeq"),
                    tlc2.util.Context.Empty));
            assertTrue(GpuCheckedSemanticSpecializations.trustedKvsnapFailure(tool)
                    .contains("KVsnap"));
            try {
                GpuCheckedTlaSuccessorCompiler.compileActions(tool, initial,
                        tool.getActions(), tool.getInvariants(), tool.getImpliedActions(), null, true);
                org.junit.Assert.fail("unrelated SetToSeq must reject semantic specialization");
            } catch (RuntimeException expected) {
                assertTrue(expected.getMessage(), expected.getMessage().contains("SetToSeq"));
            }
        } finally {
            ToolIO.setUserDir(previousUserDir);
        }
    }

    @Test
    public void gpuSemanticBackendIsOptInAndCapturesTheSixTxPermutations()
            throws Exception {
        final String previousProfile = System.getProperty(
                GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        final String previousBackend = System.getProperty(
                GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
        final String previousUserDir = ToolIO.getUserDir();
        final Path repository = findRepositoryRoot();
        final Path probes = repository.resolve("gpu_support_probes");
        final Path models = repository.resolve("experiment/simple/KVStore");
        System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY,
                Profile.CHECKED_AUTO.toString());
        ToolIO.setUserDir(probes.toString());
        final FastTool tool = new FastTool("", "MCKVsnap", "MCKVsnap",
                new SimpleFilenameToStream(new String[] {
                        models.toString(), probes.toString(),
                        repository.toString()
                }), Tool.Mode.MC);
        final StateVec initialStates = tool.getInitStates();
        final TLCState prototype = initialStates.first();
        final CheckedValueEncoder.EncodedSemanticState encoded =
                CheckedValueEncoder.encodeSemanticState(prototype);
        final LiveCheck liveCheck = new LiveCheck(tool,
                System.getProperty("java.io.tmpdir"),
                new DummyBucketStatistics());
        try {
            final GpuCheckedTlaSuccessorIR ir =
                    GpuCheckedTlaSuccessorCompiler.compileActions(tool,
                            prototype, tool.getActions(), tool.getInvariants(),
                            tool.getImpliedActions(), liveCheck, true);
            final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(
                    tool, initialStates.size(), false, true);

            System.setProperty(
                    GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "host");
            final GpuCheckedSemanticDescriptor host =
                    GpuCheckedSemanticDescriptor.select(tool, plan, ir,
                            encoded, liveCheck);
            assertFalse(host.requested());
            assertFalse(host.enabled());

            System.setProperty(
                    GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "gpu");
            final GpuCheckedSemanticDescriptor gpu =
                    GpuCheckedSemanticDescriptor.select(tool, plan, ir,
                            encoded, liveCheck);
            assertTrue(gpu.fallbackReason(), gpu.enabled());
            assertEquals(6, gpu.permutationCount());
            assertArrayEquals(new int[] { 0 }, gpu.invariantOrdinals());
            assertEquals(1, gpu.snapshotInvariantOrdinal());

            final int modelsCount = gpu.modelCount();
            final int[] map = gpu.permutationMap();
            final Set<String> rows = new HashSet<String>();
            final Set<Integer> changed = new HashSet<Integer>();
            for (int permutation = 0; permutation < gpu.permutationCount();
                    permutation++) {
                final int[] row = Arrays.copyOfRange(map,
                        permutation * modelsCount,
                        (permutation + 1) * modelsCount);
                final boolean[] seen = new boolean[modelsCount];
                for (int model = 0; model < modelsCount; model++) {
                    assertTrue(row[model] >= 0 && row[model] < modelsCount);
                    assertFalse(seen[row[model]]);
                    seen[row[model]] = true;
                    if (row[model] != model) changed.add(model);
                }
                rows.add(Arrays.toString(row));
            }
            assertEquals(6, rows.size());
            assertEquals(3, changed.size());

            final GpuCheckedSemanticDescriptor noLiveCheck =
                    GpuCheckedSemanticDescriptor.select(tool, plan, ir,
                            encoded, null);
            assertTrue(noLiveCheck.requested());
            assertFalse(noLiveCheck.enabled());
            assertTrue(noLiveCheck.fallbackReason(), noLiveCheck
                    .fallbackReason().contains("liveness checker"));
        } finally {
            liveCheck.close();
            ToolIO.setUserDir(previousUserDir);
            restore(GpuCheckedExecutionPlan.PROFILE_PROPERTY, previousProfile);
            restore(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY,
                    previousBackend);
        }
    }

    @Test
    public void nestedValuesHaveOneCanonicalFingerprintAcrossTxPermutations()
            throws Exception {
        final String previousUserDir = ToolIO.getUserDir();
        final Path repository = findRepositoryRoot();
        final Path probes = repository.resolve("gpu_support_probes");
        final Path models = repository.resolve("experiment/simple/KVStore");
        ToolIO.setUserDir(probes.toString());
        final FastTool tool = new FastTool("", "MCKVsnap", "MCKVsnap",
                new SimpleFilenameToStream(new String[] {
                        models.toString(), probes.toString(),
                        repository.toString()
                }), Tool.Mode.MC);
        try {
            final TLCState state = tool.getInitStates().first().copy();
            final ModelValue t1 = modelValue("t1");
            final ModelValue t2 = modelValue("t2");
            final ModelValue t3 = modelValue("t3");
            final UniqueString owner = UniqueString.uniqueStringOf("owner");
            final UniqueString payload = UniqueString.uniqueStringOf("payload");
            final RecordValue first = new RecordValue(
                    new UniqueString[] { payload, owner },
                    new Value[] {
                            new TupleValue(new Value[] {
                                    t2, new StringValue("alpha") }),
                            t1
                    }, false);
            final RecordValue second = new RecordValue(
                    new UniqueString[] { owner, payload },
                    new Value[] {
                            t2,
                            new TupleValue(new Value[] {
                                    t3, new StringValue("beta") })
                    }, false);
            final SetEnumValue records = new SetEnumValue(
                    new Value[] { second, first }, false);
            final FcnRcdValue function = new FcnRcdValue(
                    new Value[] { t2, t1 },
                    new Value[] { second, first }, false);
            state.bind(state.getVars()[0].getName(),
                    new TupleValue(new Value[] { function, records, second }));

            final long canonical = state.fingerPrint(tool);
            final IMVPerm[] permutations = tool.getSymmetryPerms();
            // TLC omits identity; descriptor prepends it to these five rows.
            assertEquals(5, permutations.length);
            for (IMVPerm permutation : permutations) {
                final TLCState permuted = TLCState.Empty.createEmpty();
                for (int variable = 0; variable < state.getVars().length;
                        variable++) {
                    final UniqueString name = state.getVars()[variable]
                            .getName();
                    final IValue value = state.lookup(name);
                    permuted.bind(name, value.permute(permutation));
                }
                assertEquals(canonical, permuted.fingerPrint(tool));
                final CheckedValueEncoder.EncodedSemanticState encoded =
                        CheckedValueEncoder.encodeSemanticState(permuted);
                assertEquals(null, CheckedValueEncoder
                        .exactSemanticHeapFailure(encoded.heap));
                final TLCState decoded = CheckedValueEncoder
                        .decodeSemanticState(encoded, encoded.heap,
                                encoded.roots, 0, permuted.getLevel());
                assertEquals(canonical, decoded.fingerPrint(tool));
            }
        } finally {
            ToolIO.setUserDir(previousUserDir);
        }
    }

    private static ModelValue modelValue(final String name) {
        for (ModelValue value : ModelValue.mvs) {
            if (value != null && name.equals(value.val.toString())) return value;
        }
        throw new AssertionError("missing model value " + name);
    }

    private static void restore(final String property, final String value) {
        if (value == null) System.clearProperty(property);
        else System.setProperty(property, value);
    }

    private static boolean containsOpcode(final long[] program,
            final int opcode) {
        for (int index = 0; index + 1 < program.length; index += 2) {
            if (program[index] == opcode) return true;
        }
        return false;
    }
}
