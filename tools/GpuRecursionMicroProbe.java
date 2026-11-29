package tlc2.tool.gpu;

import java.nio.file.*;
import java.util.Arrays;
import tlc2.tool.*;
import tlc2.tool.impl.*;
import tlc2.util.*;
import tlc2.value.impl.*;
import util.*;

/** CPU value oracle and repeated public JNI evaluations; not an exploration benchmark. */
public final class GpuRecursionMicroProbe {
    public static void main(String[] args) throws Exception {
        String shape = args[0]; int depth = Integer.parseInt(args[1]);
        int repetitions = Integer.parseInt(args[2]);
        Path dir = Paths.get("experiment/simple/GpuRecursionProfile").toAbsolutePath();
        FP64.Init(80); ToolIO.setUserDir(dir.toString());
        FastTool tool = new FastTool("", "GpuRecursionProfile", "GpuRecursionProfile",
                new SimpleFilenameToStream(new String[]{dir.toString()}), Tool.Mode.MC);
        TLCState state = tool.getInitStates().first().copy();
        state.bind(state.getVars()[0].getName(), IntValue.gen(depth));
        // Uses the fixed small regression capacities, never a per-call allocation.
        GpuCheckedRecursiveValueTest.initialize(tool, state);
        tla2sany.semantic.ExprNode expression = tool.getSpecProcessor().getRootModule()
                .getOpDef(shape + "OK").getBody();
        if (!((BoolValue) tool.eval(expression, Context.Empty, state, state, EvalControl.Clear)).val)
            throw new AssertionError("CPU oracle is false");
        GpuCheckedTlaIR ir = GpuCheckedTlaIRCompiler.compile(tool, Context.Empty,
                state.getVars(), expression);
        GpuCheckedTlaIR.EvaluationInput in = ir.prepare(
                CheckedValueEncoder.encodeSemanticState(state), CheckedValueEncoder.encodeSemanticState(state));
        double[] elapsed = new double[repetitions];
        for (int i = -10; i < repetitions; i++) {
            long begin = System.nanoTime();
            long[] result = GPUCheckedKernel.evalIR(in.program, in.heap, in.currentRoots, in.nextRoots);
            if (i >= 0) elapsed[i] = (System.nanoTime() - begin) / 1e6;
            if (result[0] != 0 || result[1] != 1) throw new AssertionError(Arrays.toString(result));
        }
        Arrays.sort(elapsed);
        System.out.printf("RECURSION_MICRO shape=%s depth=%d repetitions=%d warmup=10 has_calls=%s ir_words=%d jni_median_ms=%.9f jni_min_ms=%.9f jni_max_ms=%.9f cpu_oracle=true%n",
                shape, depth, repetitions, ir.hasCalls(), in.program.length,
                elapsed[repetitions / 2], elapsed[0], elapsed[repetitions - 1]);
        System.exit(0);
    }
}
