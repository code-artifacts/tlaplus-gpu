package tlc2.tool.gpu;

import static org.junit.Assert.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import org.junit.Assume;
import org.junit.Test;

import tlc2.tool.TLCState;
import tlc2.tool.Action;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import tlc2.util.Context;
import tlc2.value.impl.*;
import util.SimpleFilenameToStream;
import util.ToolIO;
import util.UniqueString;

/** CPU TLC fingerprints are the oracle, including full-state symmetry before VIEW. */
public class GpuCheckedViewTest {
    @Test public void projection() throws Exception { verify("Projection", false, false); }
    @Test public void reversedProjection() throws Exception { verify("Reverse", false, false); }
    @Test public void singleVariable() throws Exception { verify("Scalar", false, false); }
    @Test public void constant() throws Exception { verify("Constant", false, false); }
    @Test public void emptyTuple() throws Exception { verify("Empty", false, false); }
    @Test public void booleanExpression() throws Exception { verify("Boolean", false, false); }
    @Test public void computedTuple() throws Exception { verify("Computed", false, false); }
    @Test public void conditionalExpression() throws Exception { verify("Conditional", false, false); }
    @Test public void moduleSubstitution() throws Exception { verify("InstanceView", false, false); }
    @Test public void lexicalBindings() throws Exception { verify("Lexical", false, false); }
    @Test public void structuredExpression() throws Exception { verify("Structured", false, false); }
    @Test public void nestedProjectionValues() throws Exception { verify("Projection", false, true); }
    @Test public void symmetryBeforeView() throws Exception { verify("ZOnly", true, false); }

    private void verify(final String name, final boolean symmetry, final boolean nested) throws Exception {
        Assume.assumeTrue(Boolean.getBoolean("tlc.gpu.checked.test.device"));
        final String dir = ToolIO.getUserDir();
        final Map<String, String> properties = new HashMap<>();
        try {
            setup(properties);
            final FastTool tool = tool(name, symmetry);
            final TLCState initial = tool.getInitStates().first();
            // The device descriptor freezes the string table before execution.
            // These names belong to the synthetic nested values below.
            if (nested) {
                CheckedValueEncoder.registerSemanticString("items");
                CheckedValueEncoder.registerSemanticString("map");
            }
            GpuCheckedAutoFrontier.init(1024, initial.getVars().length, tool,
                    GpuCheckedExecutionPlan.select(tool, 1, false, false), null, null);
            GpuCheckedAutoFrontier.appendInitial(initial);
            GpuCheckedAutoFrontier.finishInitial();
            assertEquals("CHECKED_AUTO_UNIFIED", GpuCheckedAutoFrontier.backendName());
            final TLCState first = initial.copy();
            if (symmetry) {
                bind(first, "a", model("n2"));
                bind(first, "z", model("n1"));
            } else if (nested) {
                bind(first, "a", new RecordValue(new UniqueString[] {
                        UniqueString.uniqueStringOf("items"), UniqueString.uniqueStringOf("map") },
                        new Value[] {new SetEnumValue(new Value[] {IntValue.gen(3), IntValue.gen(1)}, false),
                            new FcnRcdValue(new Value[] {IntValue.gen(2), IntValue.gen(1)},
                                new Value[] {new TupleValue(new Value[] {IntValue.gen(7)}),
                                    new TupleValue(new Value[] {IntValue.gen(8)})}, false)}, false));
            }
            final TLCState same = first.copy();
            bind(same, "hidden", IntValue.gen(19));
            if (nested) {
                bind(same, "a", new RecordValue(new UniqueString[] {
                        UniqueString.uniqueStringOf("map"), UniqueString.uniqueStringOf("items") },
                        new Value[] {new FcnRcdValue(new Value[] {IntValue.gen(1), IntValue.gen(2)},
                            new Value[] {new TupleValue(new Value[] {IntValue.gen(8)}),
                                new TupleValue(new Value[] {IntValue.gen(7)})}, false),
                            new SetEnumValue(new Value[] {IntValue.gen(1), IntValue.gen(3)}, false)}, false));
            }
            final long[] one = identity(tool, first);
            final long[] two = identity(tool, same);
            assertArrayEquals("ignored state field must affect neither fingerprint nor digest", one, two);
            final int[] ids = GPUCheckedKernel.semanticValidationVisitedIds(
                    new long[] {one[0], two[0]}, new long[] {one[1], two[1]});
            assertEquals("VIEW-equivalent states share the GPU stable ID", ids[0], ids[1]);
            if (!nested && !symmetry) {
                final TLCState other = first.copy();
                bind(other, "a", IntValue.gen(name.equals("Boolean") ? 2 : 1));
                final long[] three = identity(tool, other);
                if (!name.equals("Constant") && !name.equals("Empty")) {
                    assertNotEquals(one[0], three[0]);
                    assertNotEquals(one[1], three[1]);
                }
            }
        } finally {
            GpuCheckedSemanticRuntime.reset();
            GpuCheckedNativeBackend.select(false);
            for (Map.Entry<String,String> p : properties.entrySet()) {
                if (p.getValue() == null) System.clearProperty(p.getKey());
                else System.setProperty(p.getKey(), p.getValue());
            }
            ToolIO.setUserDir(dir);
        }
    }

    private static long[] identity(final FastTool tool, final TLCState state) {
        final long expected = state.fingerPrint(tool);
        final CheckedValueEncoder.EncodedSemanticState encoded = CheckedValueEncoder.encodeSemanticState(state);
        final long[] pair = GPUCheckedKernel.semanticValidationViewIdentity(encoded.heap, encoded.roots);
        assertEquals("fingerprint must match CPU TLC VIEW semantics", expected, pair[0]);
        return pair;
    }

    @Test public void rejectsComplexSymmetryBeforeExecution() throws Exception {
        final String dir = ToolIO.getUserDir();
        try {
            final FastTool tool = tool("Structured", true);
            try {
                GpuCheckedView.compile(tool, tool.getInitStates().first().getVars());
                fail("unsupported symmetry composition must be explicit");
            } catch (UnsupportedOperationException expected) {
                assertTrue(expected.getMessage().contains("SYMMETRY"));
            }
        } finally { ToolIO.setUserDir(dir); }
    }

    @Test public void rejectsHostIdentityForView() {
        final Map<String, String> previous = new HashMap<>();
        try {
            set(previous, GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-auto");
            set(previous, GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "host");
            try {
                GpuCheckedExecutionPlan.forRequirements(GpuCheckedExecutionPlan.Profile.CHECKED_AUTO,
                        java.util.EnumSet.of(GpuCheckedExecutionPlan.Requirement.VIEW));
                fail("VIEW requires the unified GPU identity path");
            } catch (UnsupportedOperationException expected) {
                assertTrue(expected.getMessage().contains("VIEW"));
            }
        } finally {
            for (Map.Entry<String, String> p : previous.entrySet()) {
                if (p.getValue() == null) System.clearProperty(p.getKey());
                else System.setProperty(p.getKey(), p.getValue());
            }
        }
    }

    @Test public void compilesRecursiveNextUsingCallFrames() throws Exception {
        final String dir = ToolIO.getUserDir();
        try {
            final Path directory = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot().resolve("gpu_generic_tests");
            ToolIO.setUserDir(directory.toString());
            final FastTool tool = new FastTool("", "GGpuViewBindings", "GGpuViewBindings",
                    new SimpleFilenameToStream(new String[] {directory.toString()}), Tool.Mode.MC);
            final Action recursive = new Action(tool.getSpecProcessor().getRootModule()
                    .getOpDef("RecursiveNext").getBody(), Context.Empty);
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, tool.getInitStates().first(), new Action[] {recursive});
            boolean calls = false;
            for (int pc = 0; pc < ir.exprProgram().length; pc += 2) {
                calls |= ir.exprProgram()[pc] == GpuCheckedTlaIR.OP_CALL
                        || ir.exprProgram()[pc] == GpuCheckedTlaIR.OP_TAILCALL;
            }
            assertTrue("recursive value Next must retain an executable call", calls);
        } finally { ToolIO.setUserDir(dir); }
    }

    private static FastTool tool(final String view, final boolean symmetry) throws Exception {
        FP64.Init(80);
        final Path directory = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot().resolve("gpu_generic_tests");
        ToolIO.setUserDir(directory.toString());
        final Path cfg = Files.createTempFile("gpu-view-", ".cfg");
        Files.writeString(cfg, "CONSTANT Nodes = {n1, n2}\nINIT Init\nNEXT Next\nVIEW " + view
                + (symmetry ? "\nSYMMETRY Symmetry" : "") + "\n");
        return new FastTool("", "GGpuView", cfg.toString().substring(0, cfg.toString().length()-4),
                new SimpleFilenameToStream(new String[] {directory.toString()}), Tool.Mode.MC);
    }

    private static void setup(final Map<String,String> previous) {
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
    }
    private static void set(final Map<String,String> previous, final String key, final String value) {
        previous.putIfAbsent(key, System.getProperty(key));System.setProperty(key, value);
    }
    private static void bind(final TLCState state, final String name, final Value value) {
        state.bind(UniqueString.uniqueStringOf(name), value);
    }
    private static ModelValue model(final String name) {
        for (ModelValue value : ModelValue.mvs) if (value != null && value.toString().equals(name)) return value;
        throw new AssertionError(name);
    }
}
