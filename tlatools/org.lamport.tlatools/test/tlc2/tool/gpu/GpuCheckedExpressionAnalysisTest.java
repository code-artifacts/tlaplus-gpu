package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static tlc2.tool.gpu.GpuCheckedTlaIR.*;

import org.junit.Test;

public class GpuCheckedExpressionAnalysisTest {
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
        assertEquals(64, callLocalPrefix(new long[] {OP_EVAL_ARGUMENT + 1, 0}, 0, 2));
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
