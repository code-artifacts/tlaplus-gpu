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

    @Before
    public void rememberProfile() {
        previousProfile = System.getProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        System.clearProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
    }

    @After
    public void restoreProfile() {
        if (previousProfile == null) {
            System.clearProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY);
        } else {
            System.setProperty(GpuCheckedExecutionPlan.PROFILE_PROPERTY, previousProfile);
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
}
