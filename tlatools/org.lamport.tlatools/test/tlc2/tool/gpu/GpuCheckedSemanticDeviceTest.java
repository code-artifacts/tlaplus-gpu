package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.Assume;
import org.junit.Test;

import tla2sany.semantic.OpDefNode;
import tlc2.tool.TLCState;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Profile;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.Context;
import tlc2.util.FP64;
import tlc2.value.IMVPerm;
import tlc2.value.IValue;
import tlc2.value.impl.FcnRcdValue;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.ModelValue;
import tlc2.value.impl.RecordValue;
import tlc2.value.impl.SetEnumValue;
import tlc2.value.impl.StringValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import util.SimpleFilenameToStream;
import util.ToolIO;
import util.UniqueString;

/** Native oracle test; requires an explicitly enabled NVIDIA test host. */
public class GpuCheckedSemanticDeviceTest {
    @Test
    public void deviceCanonicalizationAndSetToSeqMatchTlc() throws Exception {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.device=true",
                Boolean.getBoolean("tlc.gpu.checked.test.device"));
        final Map<String, String> previous = new HashMap<String, String>();
        final String previousUserDir = ToolIO.getUserDir();
        try {
            set(previous, GpuCheckedExecutionPlan.PROFILE_PROPERTY, Profile.CHECKED_AUTO.toString());
            set(previous, GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "unified");
            set(previous, "tlc.gpu.generic.frontier", "gpu-segmented");
            set(previous, "tlc.gpu.generic.max.states", "1024");
            set(previous, "tlc.gpu.generic.hash.capacity", "8192");
            set(previous, "tlc.gpu.generic.heap.extra.words", "1048576");
            set(previous, "tlc.gpu.generic.frontier.segment.max.states", "1024");
            set(previous, "tlc.gpu.generic.gpu.segment.accepted.max.states", "4096");
            set(previous, "tlc.gpu.generic.gpu.segment.output.max.states", "1024");
            set(previous, "tlc.gpu.generic.gpu.segment.output.heap.words", "1048576");
            set(previous, "tlc.gpu.generic.gpu.segment.share.capacity", "4096");
            final Path repository = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
            ToolIO.setUserDir(repository.resolve("gpu_support_probes").toString());
            FP64.Init(80);
            final FastTool tool = new FastTool("", "MCKVsnap", "MCKVsnap",
                    new SimpleFilenameToStream(new String[] {
                        repository.resolve("experiment/simple/KVStore").toString(),
                        repository.resolve("gpu_support_probes").toString()
                    }), Tool.Mode.MC);
            final TLCState initial = tool.getInitStates().first();
            final ModelValue t1 = model("t1"), t2 = model("t2"), t3 = model("t3");
            final UniqueString owner = UniqueString.uniqueStringOf("owner");
            final UniqueString payload = UniqueString.uniqueStringOf("payload");
            final RecordValue first = new RecordValue(new UniqueString[] { owner, payload },
                    new Value[] { t1, new TupleValue(new Value[] { t2, new StringValue("alpha") }) }, false);
            final RecordValue second = new RecordValue(new UniqueString[] { payload, owner },
                    new Value[] { new TupleValue(new Value[] { t3, new StringValue("beta") }), t2 }, false);
            final TLCState nested = initial.copy();
            nested.bind(initial.getVars()[0].getName(), new TupleValue(new Value[] {
                new FcnRcdValue(new Value[] { t2, t1 }, new Value[] { second, first }, false),
                new SetEnumValue(new Value[] { second, first }, false), second,
                IntValue.gen(Integer.MIN_VALUE), IntValue.gen(Integer.MAX_VALUE)
            }));
            final List<TLCState> fingerprints = new ArrayList<TLCState>();
            fingerprints.add(initial);
            fingerprints.add(nested);
            for (IMVPerm permutation : tool.getSymmetryPerms()) {
                final TLCState permuted = TLCState.Empty.createEmpty();
                for (int variable = 0; variable < initial.getVars().length; variable++) {
                    final UniqueString name = initial.getVars()[variable].getName();
                    permuted.bind(name, nested.lookup(name).permute(permutation));
                }
                fingerprints.add(permuted);
            }
            final List<CheckedValueEncoder.EncodedSemanticState> encoded = new ArrayList<>();
            for (TLCState state : fingerprints) encoded.add(CheckedValueEncoder.encodeSemanticState(state));

            // Register all test strings before the descriptor freezes its table.
            final Value[] chooseValues = {
                new SetEnumValue(),
                new SetEnumValue(new Value[] { IntValue.gen(3), IntValue.gen(1), IntValue.gen(2) }, false),
                new SetEnumValue(new Value[] { t3, t1, t2 }, false),
                new SetEnumValue(new Value[] { second, first }, false)
            };
            final List<GpuCheckedTlaIR> choices = new ArrayList<>();
            final OpDefNode setToSeq = tool.getSpecProcessor().getRootModule().getOpDef("SetToSeq");
            for (Value input : chooseValues) {
                final IValue expected = tool.eval(setToSeq.getBody(),
                        Context.Empty.cons(setToSeq.getParams()[0], input), initial);
                final GpuCheckedTlaIR.Builder builder = new GpuCheckedTlaIR.Builder(encoded.get(0).variableNames);
                builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, builder.addConstant(input));
                builder.emit(GpuCheckedTlaIR.OP_SET_TO_SEQ);
                builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, builder.addConstant(expected));
                builder.emit(GpuCheckedTlaIR.OP_EQ);
                builder.emit(GpuCheckedTlaIR.OP_RETURN);
                choices.add(builder.build());
            }
            final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.select(tool, 1, false, false);
            GpuCheckedAutoFrontier.init(1024, initial.getVars().length, tool, plan, null, null);
            GpuCheckedAutoFrontier.appendInitial(initial);
            GpuCheckedAutoFrontier.finishInitial();
            assertTrue("GPU semantic capability/init must succeed on the device test host",
                    GpuCheckedAutoFrontier.usesGpuSemanticBackend());
            for (int index = 0; index < fingerprints.size(); index++) {
                final CheckedValueEncoder.EncodedSemanticState state = encoded.get(index);
                final long[] roots = Arrays.stream(state.roots).asLongStream().toArray();
                assertEquals("native canonical fingerprint at permutation " + index,
                        fingerprints.get(index).fingerPrint(tool),
                        GPUCheckedKernel.semanticValidationFingerprints(state.heap, roots, roots.length)[0]);
            }
            for (GpuCheckedTlaIR choice : choices) {
                final GpuCheckedTlaIR.EvaluationInput input = choice.prepare(encoded.get(0), encoded.get(0));
                final long[] result = GPUCheckedKernel.evalIR(input.program, input.heap,
                        input.currentRoots, input.nextRoots);
                assertEquals("native SetToSeq evaluation status", GpuCheckedTlaIR.STATUS_OK, result[0]);
                assertEquals("native SetToSeq must equal TLC bounded CHOOSE", 1L, result[1]);
            }
            // Every lane contends for one probe chain; duplicates must share an
            // ID, and primary-fingerprint collisions must remain distinct.
            final long[] colliding = new long[256];
            final long[] digests = new long[256];
            for (int index = 0; index < colliding.length; index++) {
                colliding[index] = index % 4 == 0 ? 0L : 0x9e3779b97f4a7c15L;
                digests[index] = index % 32;
            }
            final int[] ids = GPUCheckedKernel.semanticValidationVisitedIds(colliding, digests);
            final Map<String, Integer> identities = new HashMap<>();
            for (int index = 0; index < ids.length; index++) {
                assertTrue(ids[index] > 0);
                final String key = colliding[index] + ":" + digests[index];
                final Integer previousId = identities.putIfAbsent(key, ids[index]);
                if (previousId != null) assertEquals(previousId.intValue(), ids[index]);
            }
            assertEquals("digest collision chains must not merge distinct keys",
                    identities.size(), new java.util.HashSet<>(identities.values()).size());
            assertArrayEquals("IDs remain stable across subsequent kernels", ids,
                    GPUCheckedKernel.semanticValidationVisitedIds(colliding, digests));
        } finally {
            for (Map.Entry<String, String> property : previous.entrySet()) {
                if (property.getValue() == null) System.clearProperty(property.getKey());
                else System.setProperty(property.getKey(), property.getValue());
            }
            ToolIO.setUserDir(previousUserDir);
        }
    }

    private static ModelValue model(final String name) {
        for (ModelValue value : ModelValue.mvs) if (name.equals(value.val.toString())) return value;
        throw new AssertionError("missing model value " + name);
    }

    private static void set(final Map<String, String> previous, final String key, final String value) {
        previous.put(key, System.getProperty(key));
        System.setProperty(key, value);
    }
}
