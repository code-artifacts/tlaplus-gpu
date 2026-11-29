package tlc2.tool.gpu;

import tlc2.tool.*;
import tlc2.tool.impl.FastTool;

/** One dynamic successor exceeds the output frontier heap; failure must precede publication. */
public final class GpuNormalizedFrontierLimit {
    public static void main(String[] args) throws Exception {
        System.setProperty("tlc.gpu.generic.gpu.segment.output.heap.words","1024");
        FastTool tool=GpuLegacy64Checks.tool("gpu_generic_tests","GGpuNormalizedFrontierLimit","GGpuNormalizedFrontierLimit");
        StateVec initial=tool.getInitStates();
        try {
            GpuCheckedAutoFrontier.init(1024,1,tool,GpuCheckedExecutionPlan.select(tool,1,true,false),null,null);
            GpuCheckedAutoFrontier.appendInitial(initial.first());GpuCheckedAutoFrontier.finishInitial();
            long depth=GpuCheckedAutoFrontier.stats()[3];boolean failed=false;
            try {GpuCheckedAutoFrontier.step();}
            catch(RuntimeException expected) {
                System.out.println("FRONTIER_EXPECTED "+expected);
                failed=expected.toString().contains("one accepted state exceeds GPU-segmented output heap or sharing capacity");
            }
            GpuSharedRuntimeChecks.need(failed,"wrong/missing output frontier capacity failure");
            GpuSharedRuntimeChecks.need(GPUCheckedKernel.genericFrontierStats()[3]==depth,"native committed failing frontier");
            GpuSharedRuntimeChecks.rejectContinuation(depth);
            System.out.println("NORMALIZED_FRONTIER_LIMIT_PASS");
        } finally {
            GPUCheckedKernel.genericFrontierInit(0,0,0,0,0,false,0,0,0,0,0,0,0,0,0,0,-1,0,-1,0,0L,null,null,false,false,false,false);
        }
    }
}
