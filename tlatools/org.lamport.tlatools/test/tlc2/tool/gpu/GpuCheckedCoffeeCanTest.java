package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class GpuCheckedCoffeeCanTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedCoffeeCanTest() {
        super("experiment/simple/CoffeeCan", "CoffeeCan", "CoffeeCanNext",
                true, true);
    }

    @Test
    public void compilesSafetyAndWeakFairnessLabelsOnGpu() throws Exception {
        final GpuCheckedTlaSuccessorIR ir =
                compileWithSemanticChecks("CoffeeCanChecked");
        assertEquals(2, ir.actionPropertyOrdinals().length);
        assertEquals(0, ir.hostActionPropertyOrdinals().length);
        assertEquals(5, ir.livenessActionExprCount());
        assertTrue(ir.hasGpuLivenessActionLabels());
        assertTrue(ir.livenessWeakFairMask() != 0L);
        assertTrue("tableau predicates should use GPU state-label masks",
                ir.livenessStateLabelKinds().length > 0);
        boolean hasRelationLabel = false;
        for (int kind : ir.livenessStateLabelKinds()) {
            hasRelationLabel |= kind == 1 || kind == 2;
        }
        assertTrue("ENABLED Termination should lower to a relation label",
                hasRelationLabel);
        assertTrue("CoffeeCan should use compact CSR liveness",
                ir.supportsCompactLiveness());
    }
}
