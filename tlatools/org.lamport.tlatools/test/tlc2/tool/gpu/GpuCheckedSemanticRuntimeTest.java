package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.fail;

import org.junit.After;
import org.junit.Test;

public class GpuCheckedSemanticRuntimeTest {
    @After
    public void reset() {
        GpuCheckedSemanticRuntime.reset();
    }

    @Test
    public void fallbackIsAllowedBeforeAnyGpuStateIsAccepted() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedSemanticRuntime.fallback("unsupported tableau");
        assertFalse(GpuCheckedSemanticRuntime.isActive());
        assertEquals(GpuCheckedSemanticRuntime.State.FALLBACK, GpuCheckedSemanticRuntime.state());
        assertEquals("unsupported tableau", GpuCheckedSemanticRuntime.reason());
    }

    @Test
    public void activeGpuSemanticsCannotSilentlyFallBack() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedSemanticRuntime.activate();
        try {
            GpuCheckedSemanticRuntime.fallback("capacity");
            fail("active visited must not be replaced by another backend");
        } catch (IllegalStateException expected) {
            assertEquals(GpuCheckedSemanticRuntime.State.ACTIVE, GpuCheckedSemanticRuntime.state());
        }
        GpuCheckedSemanticRuntime.fail("SCC witness exceeds capacity");
        assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
        assertEquals("SCC witness exceeds capacity", GpuCheckedSemanticRuntime.reason());
        try {
            GpuCheckedSemanticRuntime.activate();
            fail("failed execution cannot resume with partially committed state");
        } catch (IllegalStateException expected) {
            assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
        }
        try {
            GpuCheckedSemanticRuntime.fallback("host retry");
            fail("a failed GPU run cannot be reported as a host fallback");
        } catch (IllegalStateException expected) {
            assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
            assertEquals("SCC witness exceeds capacity", GpuCheckedSemanticRuntime.reason());
        }
    }

    @Test
    public void separatesCapacityFailuresFromInvariantViolations() {
        assertEquals(GpuCheckedSemanticRuntime.FailureClass.CAPACITY,
                GpuCheckedSemanticRuntime.classifyStatus(9));
        assertEquals(GpuCheckedSemanticRuntime.FailureClass.SEMANTIC,
                GpuCheckedSemanticRuntime.classifyStatus(10));
        assertEquals(GpuCheckedSemanticRuntime.FailureClass.CUDA,
                GpuCheckedSemanticRuntime.classifyStatus(1700));
    }
}
