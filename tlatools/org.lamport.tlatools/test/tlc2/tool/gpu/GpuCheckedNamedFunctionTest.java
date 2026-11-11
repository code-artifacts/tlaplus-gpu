package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.Assume;
import org.junit.Test;

import tla2sany.semantic.OpDefNode;
import tlc2.tool.EvalControl;
import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.Context;
import tlc2.util.FP64;
import tlc2.value.impl.BoolValue;
import tlc2.value.impl.IntValue;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Named finite functions must keep lexical bindings and read runtime states. */
public class GpuCheckedNamedFunctionTest {
    private static final String[] PREDICATES = { "ScalarOK", "MatrixOK", "TupleOK",
            "CaptureOK", "AfterOK", "RecordOK", "ScalarZero", "CapturedSeven", "AfterZero",
            "BoolScalarOK", "BoolMatrixOK", "TupleBoolOK", "ChooseOrderOK" };

    @Test public void compilesNamedFunctionsAndRecordProductsWithoutCuda() throws Exception {
        final String userDir = ToolIO.getUserDir();
        try {
            final FastTool tool = tool();
            final TLCState prototype = tool.getInitStates().first();
            final Map<String, GpuCheckedTlaIR> compiled = compile(tool, prototype);
            assertEquals(PREDICATES.length, compiled.size());
            final CheckedValueEncoder.EncodedSemanticState encoded =
                    CheckedValueEncoder.encodeSemanticState(prototype);
            for (GpuCheckedTlaIR ir : compiled.values()) {
                // Preparing also serializes the lazy finite record product.
                assertTrue(ir.prepare(encoded, encoded).program.length > 0);
            }
            assertTrue(GpuCheckedTlaSuccessorCompiler.compileActions(tool, prototype,
                    tool.getActions()).branchTable().length > 0);
        } finally {
            ToolIO.setUserDir(userDir);
        }
    }

    @Test public void deviceFunctionsMatchTlcAcrossCurrentAndNextStates() throws Exception {
        Assume.assumeTrue("requires -Dtlc.gpu.checked.test.device=true",
                Boolean.getBoolean("tlc.gpu.checked.test.device"));
        final String userDir = ToolIO.getUserDir();
        final Map<String, String> previous = new HashMap<>();
        try {
            GpuCheckedSemanticRuntime.reset();
            set(previous, GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-auto");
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
            FP64.Init(80);
            final FastTool tool = tool();
            final TLCState prototype = tool.getInitStates().first();
            // Compile every constant before descriptor string registration freezes.
            final Map<String, GpuCheckedTlaIR> compiled = compile(tool, prototype);
            GpuCheckedAutoFrontier.init(1024, prototype.getVars().length, tool,
                    GpuCheckedExecutionPlan.select(tool, 1, false, false), null, null);
            GpuCheckedAutoFrontier.appendInitial(prototype);
            GpuCheckedAutoFrontier.finishInitial();
            assertEquals("CHECKED_AUTO_UNIFIED", GpuCheckedAutoFrontier.backendName());
            for (int current = 0; current <= 2; current++) {
                for (int next = 0; next <= 2; next++) {
                    final TLCState s0 = state(prototype, current);
                    final TLCState s1 = state(prototype, next);
                    for (Map.Entry<String, GpuCheckedTlaIR> entry : compiled.entrySet()) {
                        final OpDefNode def = tool.getSpecProcessor().getRootModule().getOpDef(entry.getKey());
                        final boolean expected = ((BoolValue) tool.eval(def.getBody(), Context.Empty,
                                s0, s1, EvalControl.Clear)).val;
                        final GpuCheckedTlaIR.EvaluationInput input = entry.getValue().prepare(
                                CheckedValueEncoder.encodeSemanticState(s0),
                                CheckedValueEncoder.encodeSemanticState(s1));
                        final long[] result = GPUCheckedKernel.evalIR(input.program, input.heap,
                                input.currentRoots, input.nextRoots);
                        final String label = entry.getKey() + " current=" + current + " next=" + next;
                        assertEquals(label, GpuCheckedTlaIR.STATUS_OK, result[0]);
                        assertEquals(label, expected ? 1L : 0L, result[1]);
                    }
                }
            }
            // Exhaust this finite fixture through unified GPU Next and visited.
            assertEquals(1, GpuCheckedAutoFrontier.step());
            assertEquals(1, GpuCheckedAutoFrontier.step());
            assertEquals(0, GpuCheckedAutoFrontier.step());
            assertEquals(3, GpuCheckedAutoFrontier.stats()[1]);
        } finally {
            GpuCheckedSemanticRuntime.reset();
            GpuCheckedNativeBackend.select(false);
            for (Map.Entry<String, String> entry : previous.entrySet()) {
                if (entry.getValue() == null) System.clearProperty(entry.getKey());
                else System.setProperty(entry.getKey(), entry.getValue());
            }
            ToolIO.setUserDir(userDir);
        }
    }

    private static FastTool tool() throws Exception {
        final Path directory = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot().resolve("gpu_generic_tests");
        ToolIO.setUserDir(directory.toString());
        return new FastTool("", "GGpuNamedFunctionsSmall", "GGpuNamedFunctionsSmall",
                new SimpleFilenameToStream(new String[] { directory.toString() }), Tool.Mode.MC);
    }

    private static Map<String, GpuCheckedTlaIR> compile(final FastTool tool, final TLCState prototype) {
        final Map<String, GpuCheckedTlaIR> compiled = new LinkedHashMap<>();
        for (String name : PREDICATES) {
            compiled.put(name, GpuCheckedTlaIRCompiler.compile(tool, Context.Empty,
                    prototype.getVars(), tool.getSpecProcessor().getRootModule().getOpDef(name).getBody()));
        }
        return compiled;
    }

    private static TLCState state(final TLCState prototype, final int value) {
        final TLCState state = prototype.copy();
        state.bind(prototype.getVars()[0].getName(), IntValue.gen(value));
        return state;
    }

    private static void set(final Map<String, String> previous, final String key, final String value) {
        previous.putIfAbsent(key, System.getProperty(key));
        System.setProperty(key, value);
    }
}
