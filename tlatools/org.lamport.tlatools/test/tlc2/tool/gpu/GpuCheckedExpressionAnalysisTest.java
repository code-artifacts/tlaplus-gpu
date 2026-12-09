package tlc2.tool.gpu;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static tlc2.tool.gpu.GpuCheckedTlaIR.*;

import java.nio.file.Path;

import org.junit.Test;

import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import util.SimpleFilenameToStream;
import util.ToolIO;

public class GpuCheckedExpressionAnalysisTest {
    @Test
    public void compilesStandardIntegerNegationInMCPaxosInvariants() {
        final Path repository = AbstractGpuCheckedSimpleModelTest.findRepositoryRoot();
        final String previousUserDir = ToolIO.getUserDir();
        try {
            ToolIO.setUserDir(repository.toString());
            final FastTool tool = new FastTool("", "MCPaxos", "MCPaxos",
                    new SimpleFilenameToStream(new String[] { repository.toString() }), Tool.Mode.MC);
            final GpuCheckedTlaSuccessorIR ir = GpuCheckedTlaSuccessorCompiler.compileActions(
                    tool, tool.getInitStates().first(), tool.getActions(), tool.getInvariants(),
                    tool.getImpliedActions(), null, true);

            assertArrayEquals(new int[] { 0, 1 }, ir.invariantOrdinals());
            final int inv = ir.invariantExprFirst() + 1;
            final int start = (int) ir.exprStarts()[inv];
            final int end = start + (int) ir.semanticDeviceExprLens()[inv];
            boolean hasDirectMembership = false;
            for (int pc = start; pc < end; pc += 2) {
                assertTrue("Inv should not construct its powerset", ir.exprProgram()[pc] != OP_SUBSET);
                hasDirectMembership |= ir.exprProgram()[pc] == OP_FCN_POWERSET_MEMBER;
            }
            assertTrue(hasDirectMembership);
            for (int ordinal : ir.invariantOrdinals()) {
                // The ordinary compiler must still lower Neg. The predicate compiler
                // may subsequently fold the constant -1 into the immutable heap.
                final long[] program = GpuCheckedTlaIRCompiler.compile(tool,
                        tool.getInvariants()[ordinal].con, tool.getInitStates().first().getVars(),
                        tool.getInvariants()[ordinal].pred).program();
                boolean hasNegation = false;
                for (int pc = 0; pc < program.length; pc += 2) {
                    hasNegation |= program[pc] == OP_NEG;
                }
                assertTrue("invariant " + ordinal + " should contain OP_NEG", hasNegation);
            }
        } finally {
            ToolIO.setUserDir(previousUserDir);
        }
    }

    @Test
    public void callInterpreterIsSelectedPerExpression() {
        final long[] program = { OP_LOAD_VAR, 0, OP_RETURN, 0, OP_EVAL_ARGUMENT, 0, OP_SUBRETURN, 0 };
        assertFalse(requiresCallInterpreter(program, 0, 4));
        assertTrue(requiresCallInterpreter(program, 4, 4));
        for (int op = OP_CALL; op <= OP_EVAL_ARGUMENT; op++) {
            assertTrue(requiresCallInterpreter(new long[] {op, 0}, 0, 2));
        }
    }

    @Test
    public void localPrefixIncludesSlotsInEmbeddedCode() {
        final long[] program = { OP_THUNK, 6, OP_RETURN, 0, OP_FUNCTION, 1L << 32,
                OP_FORCE_LOCAL, 5, OP_EXISTS_BEGIN, 10L << 32, OP_EXISTS_NEXT, 8,
                OP_EXCEPT_SAVE_AT, 13L << 32 | 1, OP_SUBRETURN, 0 };
        assertEquals(14, callLocalPrefix(program, 0, program.length));
        assertEquals(0, callLocalPrefix(new long[] {OP_RETURN, 0}, 0, 2));
        assertEquals(64, callLocalPrefix(new long[] {OP_FORCE_LOCAL, 64}, 0, 2));
        assertEquals(64, callLocalPrefix(new long[] {OP_FCN_POWERSET_MEMBER + 1, 0}, 0, 2));
    }

    @Test
    public void identifiesDirectStateOnlyMembershipWithoutARecursiveFrame() {
        final long[] powerset = { OP_LOAD_VAR, 2, OP_LOAD_CONST, 1, OP_POWERSET_MEMBER, 0, OP_RETURN, 0 };
        assertFalse(requiresCallInterpreter(powerset, 0, powerset.length));
        assertEquals(Long.MIN_VALUE | (1L << 62) | (1L << 61) | (1L << 44),
                invariantDependencyDescriptor(powerset, 0, powerset.length));
        final long[] function = { OP_LOAD_VAR, 0, OP_LOAD_CONST, 1, OP_LOAD_VAR, 2,
                OP_FCN_POWERSET_MEMBER, 0, OP_RETURN, 0 };
        assertTrue(incrementalFunctionInvariant(function, 0, function.length));
        function[4] = OP_LOAD_LOCAL;
        assertFalse(incrementalFunctionInvariant(function, 0, function.length));
    }

    @Test
    public void onlyWorkIndependentOfCurrentChoiceIsReusable() {
        final long[] source = { OP_LOAD_VAR, 0, OP_LOAD_CONST, 1, OP_ADD, 0, OP_RETURN, 0 };
        assertTrue(canReuseAcrossChoices(source, 0, source.length));
        assertFalse(canReuseAcrossChoices(source, 4, 0));
        for (int op : new int[] { OP_LOAD_NEXT_VAR, OP_LOAD_LOCAL, OP_SAVE_LOCAL, OP_CALL,
                OP_MAP_BEGIN, OP_EXCEPT_SAVE_AT }) {
            final long[] choiceDependent = source.clone();
            choiceDependent[0] = op;
            assertFalse(canReuseAcrossChoices(choiceDependent, 0, choiceDependent.length));
        }
        assertFalse(canReuseAcrossChoices(new long[] {OP_LOAD_VAR, 0, OP_RETURN, 0}, 0, 4));
    }
}
