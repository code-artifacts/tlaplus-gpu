package tlc2.tool.gpu;

import java.util.Arrays;

import tla2sany.semantic.OpDeclNode;
import tlc2.tool.ITool;
import tlc2.util.Context;

/** Prepared state identity expression; never removes variables from the state. */
final class GpuCheckedView {
    static final int VERSION = 1;
    static final int VARIABLE = 1;
    static final int TUPLE = 2;
    static final int EXPRESSION = 3;

    final int mode;
    final int[] variables;
    final GpuCheckedTlaIR expression;

    private GpuCheckedView(final int mode, final int[] variables,
            final GpuCheckedTlaIR expression) {
        this.mode = mode;
        this.variables = variables;
        this.expression = expression;
    }

    static GpuCheckedView compile(final ITool tool, final OpDeclNode[] vars) {
        if (tool.getViewSpec() == null) return null;
        final GpuCheckedTlaIR ir = GpuCheckedTlaIRCompiler.compile(
                tool, Context.Empty, vars, tool.getViewSpec());
        final long[] code = ir.program();
        for (int i = 0; i < code.length; i += 2) {
            if (code[i] == GpuCheckedTlaIR.OP_LOAD_NEXT_VAR) {
                throw new UnsupportedOperationException("GPU VIEW must be a state expression");
            }
        }
        // Inspect lowered instructions, so aliases and operator parameters get
        // the same optimization as a literal projection, without AST/name rules.
        int count = 0;
        while (count * 2 < code.length
                && code[count * 2] == GpuCheckedTlaIR.OP_LOAD_VAR) count++;
        final boolean scalar = count == 1 && code.length == 4
                && code[2] == GpuCheckedTlaIR.OP_RETURN;
        final boolean tuple = code.length == (count + 2) * 2
                && code[count * 2] == GpuCheckedTlaIR.OP_TUPLE
                && code[count * 2 + 1] == count
                && code[count * 2 + 2] == GpuCheckedTlaIR.OP_RETURN;
        if (scalar || tuple) {
            final int[] projection = new int[count];
            for (int i = 0; i < count; i++) projection[i] = Math.toIntExact(code[i * 2 + 1]);
            return new GpuCheckedView(scalar ? VARIABLE : TUPLE, projection, ir);
        }
        if (tool.hasSymmetry()) {
            throw new UnsupportedOperationException(
                    "GPU VIEW expressions with SYMMETRY currently require a variable or variable-tuple projection");
        }
        return new GpuCheckedView(EXPRESSION, new int[0], ir);
    }

    long[] program(final GpuCheckedTlaSuccessorIR ir, final long[] rebased) {
        if (mode != EXPRESSION) return new long[0];
        final int ordinal = ir.viewExpression();
        final int first = Math.toIntExact(ir.exprStarts()[ordinal]);
        return Arrays.copyOfRange(rebased, first,
                Math.addExact(first, Math.toIntExact(ir.exprLens()[ordinal])));
    }
}
