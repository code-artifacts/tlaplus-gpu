package tlc2.tool.gpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.lang.reflect.Method;
import java.lang.reflect.Modifier;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/** Library selection must be testable without loading CUDA or either JNI class. */
public class GpuCheckedNativeBackendTest {
    @Before
    @After
    public void reset() {
        GpuCheckedSemanticRuntime.reset();
        GpuCheckedNativeBackend.select(false);
    }

    @Test
    public void defaultsToFrozenHostLibrary() {
        assertFalse(GpuCheckedNativeBackend.usesSemanticLibrary());
        assertEquals("tlc_gpu_checked_host", GpuCheckedNativeBackend.libraryName());
    }

    @Test
    public void semanticSelectionHasAnIndependentName() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedNativeBackend.select(true);
        assertTrue(GpuCheckedNativeBackend.usesSemanticLibrary());
        assertEquals("tlc_gpu_checked_semantic", GpuCheckedNativeBackend.libraryName());
    }

    @Test
    public void initializationFallbackSelectsHostWithoutLoadingSemanticLibrary() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedNativeBackend.select(true);
        GpuCheckedSemanticRuntime.fallback("unsupported model");
        GpuCheckedNativeBackend.semanticBackendPrepare(false, 0, 0,
                null, null, null, null, null, null, null, 0L, 0, -1,
                null, -1, -1, -1, 0, 0L, 0L, 0L, 0L, 0L);
        assertFalse(GpuCheckedNativeBackend.usesSemanticLibrary());
        assertEquals(GpuCheckedSemanticRuntime.State.FALLBACK,
                GpuCheckedSemanticRuntime.state());
    }

    @Test
    public void activeVisitedTableCannotSwitchLibraries() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedNativeBackend.select(true);
        GpuCheckedSemanticRuntime.activate();
        assertSwitchRejected();
        GpuCheckedNativeBackend.select(true);
    }

    @Test
    public void failedSemanticRunCannotSwitchLibraries() {
        GpuCheckedSemanticRuntime.beginInitialization();
        GpuCheckedNativeBackend.select(true);
        GpuCheckedSemanticRuntime.fail("capacity exhausted");
        assertSwitchRejected();
    }

    @Test
    public void hostCannotUseSemanticValidationOrScc() {
        try {
            GpuCheckedNativeBackend.semanticValidationFingerprints(null, null, 0);
            fail("host library has no semantic validation kernel");
        } catch (IllegalStateException expected) {
            assertTrue(expected.getMessage().contains("semantic checked library"));
        }
        assertEquals(null, GpuCheckedNativeBackend.csrCycleFilterAcceptingCycle(
                false, 0L, 0, null, null, null, null, 0L, 0L, 0L, 0L, 0));
    }

    @Test
    public void frozenHostApiMatchesTheCommonSemanticApi() throws Exception {
        int count = 0;
        for (Method method : GPUCheckedHostKernel.class.getDeclaredMethods()) {
            assertTrue(Modifier.isNative(method.getModifiers()));
            final Method semanticMethod = GPUCheckedKernel.class.getDeclaredMethod(
                    method.getName(), method.getParameterTypes());
            assertEquals(method.getReturnType(), semanticMethod.getReturnType());
            assertTrue(Modifier.isNative(semanticMethod.getModifiers()));
            assertFalse(method.getName().startsWith("semantic"));
            assertFalse(method.getName().equals("csrCycleFilterAcceptingCycle"));
            count++;
        }
        assertEquals(23, count);
        assertEquals(27, GPUCheckedKernel.class.getDeclaredMethods().length);
    }

    private static void assertSwitchRejected() {
        try {
            GpuCheckedNativeBackend.select(false);
            fail("cannot replace an active or failed GPU visited table");
        } catch (IllegalStateException expected) {
            assertTrue(GpuCheckedNativeBackend.usesSemanticLibrary());
            assertTrue(expected.getMessage().contains("cannot switch"));
        }
    }
}
