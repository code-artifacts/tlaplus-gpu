package tlc2.tool.gpu;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.util.EnumSet;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import tlc2.tool.gpu.GpuCheckedExecutionPlan.Profile;
import tlc2.tool.gpu.GpuCheckedExecutionPlan.Requirement;

public class GpuCheckedExecutionPlanTest {
    private String previousProfile;
    private String previousSemanticBackend;

    @Before
    public void rememberProfile() {
        previousProfile = System.getProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        previousSemanticBackend = System.getProperty(
                GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
        System.clearProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        System.clearProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
    }

    @After
    public void restoreProfile() {
        if (previousProfile == null) {
            System.clearProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        } else {
            System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY, previousProfile);
        }
        if (previousSemanticBackend == null) {
            System.clearProperty(
                    GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY);
        } else {
            System.setProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY,
                    previousSemanticBackend);
        }
    }

    @Test
    public void legacyFastRemainsTheDefault() {
        assertFalse(GpuCheckedAutoFrontier.requested());
        assertTrue(GpuCheckedExecutionPlan.configuredProfile() == Profile.LEGACY_FAST);
    }

    @Test
    public void checkedAutoIsExplicitAndIndependent() {
        System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-auto");
        assertTrue(GpuCheckedAutoFrontier.requested());

        final GpuCheckedExecutionPlan plan = GpuCheckedExecutionPlan.forRequirements(
                Profile.CHECKED_AUTO,
                EnumSet.of(Requirement.MULTIPLE_INITIAL_STATES));
        assertTrue(plan.usesCheckedPath());
        assertFalse(plan.usesCurrentFastPath());
    }

    @Test
    public void invalidProfileDoesNotSilentlyFallBackToLegacy() {
        System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY, "checked-autp");
        try {
            GpuCheckedAutoFrontier.requested();
            fail("expected an invalid execution profile to be rejected");
        } catch (IllegalArgumentException expected) {
            assertTrue(expected.getMessage().contains("unknown GPU execution profile"));
        }
    }

    @Test
    public void checkedAutoRejectsUnsupportedGlobalSemantics() {
        try {
            GpuCheckedExecutionPlan.forRequirements(Profile.CHECKED_AUTO,
                    EnumSet.of(Requirement.STATE_OR_ACTION_CONSTRAINTS));
            fail("expected checked-auto to reject state/action constraints");
        } catch (UnsupportedOperationException expected) {
            assertTrue(expected.getMessage().contains("state/action constraints"));
        }
    }

    @Test
    public void legacyProfileDoesNotImplicitlyRequestUnifiedSemantics() {
        assertFalse(GpuCheckedExecutionPlan.isGpuSemanticBackendRequested());
        System.setProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY,
                "gpu");
        assertTrue(GpuCheckedExecutionPlan.isGpuSemanticBackendRequested());
    }

    @Test
    public void invalidSemanticBackendDoesNotSilentlyChangeTheOldPath() {
        System.setProperty(GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY,
                "gup");
        try {
            GpuCheckedExecutionPlan.isGpuSemanticBackendRequested();
            fail("expected an invalid semantic backend to be rejected");
        } catch (IllegalArgumentException expected) {
            assertTrue(expected.getMessage().contains(
                    "unknown checked GPU semantic backend"));
        }
    }
}
