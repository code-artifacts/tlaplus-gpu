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
    public void failedInitializationCannotPublishAnActiveBackend() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedSemanticRuntime.fail("unsupported tableau");
        assertFalse(GpuCheckedSemanticRuntime.isActive());
        try {
            GpuCheckedSemanticRuntime.activate();
            fail("failed backend reactivated");
        } catch (IllegalStateException expected) {
            assertEquals(GpuCheckedSemanticRuntime.State.FAILED, GpuCheckedSemanticRuntime.state());
            assertEquals("unsupported tableau", GpuCheckedSemanticRuntime.reason());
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
