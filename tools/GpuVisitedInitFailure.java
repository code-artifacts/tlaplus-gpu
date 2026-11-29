package tlc2.tool.gpu;

import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;

/** Verify a visited allocation failure reaches the real Java fail-stop boundary. */
public final class GpuVisitedInitFailure {
    public static void main(String[] args) {
        FastTool tool=GpuLegacy64Checks.tool("gpu_generic_tests","GGpuSharedChecks","GGpuSharedCapacity");
        TLCState initial=tool.getInitStates().first();
        try {
            GpuCheckedAutoFrontier.init(1024,initial.getVars().length,tool,
                    GpuCheckedExecutionPlan.select(tool,1,true,false),null,null);
            boolean failed=false;
            try {GpuCheckedAutoFrontier.appendInitial(initial);}
            catch(RuntimeException expected) {failed=true;System.out.println("VISITED_INIT_EXPECTED "+expected);}
            GpuVisitedLayoutChecks.need(failed,"partial allocation not injected");
            GpuVisitedLayoutChecks.need(GpuCheckedSemanticRuntime.state()==GpuCheckedSemanticRuntime.State.FAILED,"initialization fallback/success");
            GpuSharedRuntimeChecks.rejectContinuation(0);
            System.out.println("VISITED_INIT_FAILSTOP_PASS");
        } finally {GpuVisitedLayoutChecks.cleanup();}
    }
}
