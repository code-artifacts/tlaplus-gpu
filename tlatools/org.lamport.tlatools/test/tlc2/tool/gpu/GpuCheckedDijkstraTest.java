package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class GpuCheckedDijkstraTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedDijkstraTest() {
        super("experiment/simple/Dijkstra", "MC", "DijkstraNext",
                true, false);
    }

    @Test
    public void compilesOriginalPerProcessFairnessIntoCompactCsr() throws Exception {
        final GpuCheckedTlaSuccessorIR ir = compileWithSemanticChecks("MC");
        assertEquals(9, ir.livenessActionExprCount());
        assertEquals(9, Long.bitCount(ir.livenessWeakFairMask()));
        assertTrue(ir.hasGpuLivenessStateLabels());
        assertTrue("the original MC.cfg must avoid full-state liveness fallback",
                ir.supportsCompactLiveness());
    }
}
