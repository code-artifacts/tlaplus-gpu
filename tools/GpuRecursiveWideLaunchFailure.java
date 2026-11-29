package tlc2.tool.gpu;

import java.nio.file.Path;
import java.nio.file.Paths;
import tlc2.tool.StateVec;
import tlc2.tool.impl.FastTool;
import tlc2.tool.impl.Tool;
import tlc2.util.FP64;
import util.SimpleFilenameToStream;
import util.ToolIO;

/** Proves that a later recursive launch cannot publish a partially failed layer. */
public final class GpuRecursiveWideLaunchFailure {
    public static void main(String[] args) throws Exception {
        Path model = Paths.get(args[0]);
        ToolIO.setUserDir(model.toString());
        FP64.Init(80);
        FastTool tool = new FastTool("", "GGpuRecursiveWideLaunch", "GGpuRecursiveWideLaunchCapacity",
                new SimpleFilenameToStream(new String[] {model.toString()}), Tool.Mode.MC);
        StateVec initial = tool.getInitStates();
        GpuCheckedAutoFrontier.init(131072, initial.first().getVars().length, tool,
                GpuCheckedExecutionPlan.select(tool, initial.size(), true, false), null, null);
        for (int i = 0; i < initial.size(); i++) GpuCheckedAutoFrontier.appendInitial(initial.elementAt(i));
        GpuCheckedAutoFrontier.finishInitial();
        if (GpuCheckedAutoFrontier.step() != 17000) throw new AssertionError("wide frontier was not generated");
        long[] before = GpuCheckedAutoFrontier.stats();
        try {
            GpuCheckedAutoFrontier.step();
            throw new AssertionError("recursive capacity failure committed a layer");
        } catch (RuntimeException expected) {
            if (!expected.toString().contains("status=")) throw expected;
        }
        long[] after = GpuCheckedAutoFrontier.stats();
        if (after[3] != before[3] || after[2] != before[2]
                || GpuCheckedNativeBackend.genericFrontierStats()[3] != before[3])
            throw new AssertionError("failed layer published frontier/depth");
        if (GpuCheckedSemanticRuntime.state() != GpuCheckedSemanticRuntime.State.FAILED)
            throw new AssertionError("failed layer left runtime usable");
        try {
            GpuCheckedAutoFrontier.step();
            throw new AssertionError("failed runtime resumed exploration");
        } catch (RuntimeException expected) {
            // Failed sessions are terminal. No rollback of partial visited inserts is promised.
        }
        System.out.printf("WIDE_RECURSIVE_FAIL_STOP depth=%d frontier=%d state=FAILED no_partial_commit=true%n",
                after[3], after[2]);
        System.exit(0);
    }
}
