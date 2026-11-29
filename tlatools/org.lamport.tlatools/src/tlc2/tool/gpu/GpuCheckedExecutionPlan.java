package tlc2.tool.gpu;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Set;

import tlc2.tool.ITool;

/**
 * Selects GPU execution features once, before the frontier hot loop starts.
 * The default profile deliberately preserves the historical exploration path.
 */
public final class GpuCheckedExecutionPlan {
    public static final String PROFILE_PROPERTY = "tlc.gpu.generic.execution.profile";
    public static final String REPORT_PROPERTY = "tlc.gpu.generic.execution.report";
    public static final String SEMANTIC_BACKEND_PROPERTY =
            "tlc.gpu.checked.semantic.backend";

    public enum Profile {
        LEGACY_FAST("legacy-fast"),
        CHECKED_AUTO("checked-auto"),
        STRICT("strict");

        private final String propertyValue;

        Profile(final String propertyValue) {
            this.propertyValue = propertyValue;
        }

        static Profile parse(final String value) {
            for (Profile profile : values()) {
                if (profile.propertyValue.equalsIgnoreCase(value)) return profile;
            }
            throw new IllegalArgumentException("unknown GPU execution profile '" + value
                    + "' (expected legacy-fast, checked-auto, or strict)");
        }

        @Override
        public String toString() {
            return propertyValue;
        }
    }

    public enum Requirement {
        MULTIPLE_INITIAL_STATES("multiple initial states"),
        INVARIANTS("state invariants"),
        ACTION_PROPERTIES("action properties"),
        STATE_OR_ACTION_CONSTRAINTS("state/action constraints"),
        SYMMETRY("symmetry reduction"),
        DEADLOCK_CHECKING("deadlock checking"),
        LIVENESS("liveness checking"),
        VIEW("VIEW-based fingerprinting");

        private final String description;

        Requirement(final String description) {
            this.description = description;
        }

        @Override
        public String toString() {
            return description;
        }
    }

    private final Profile profile;
    private final EnumSet<Requirement> requirements;
    private final GpuCheckedIdentity identity;
    private final String fingerprintTraversal;

    private GpuCheckedExecutionPlan(final Profile profile, final EnumSet<Requirement> requirements) {
        this.profile = profile;
        this.requirements = requirements.clone();
        this.identity = GpuCheckedIdentity.configured();
        this.identity.validate(profile, this.requirements);
        this.fingerprintTraversal = configuredTraversal(profile, identity);
    }

    GpuCheckedIdentity identity() { return identity; }

    boolean usesFingerprintPresort() { return "presort".equals(fingerprintTraversal); }

    private static String configuredTraversal(final Profile profile, final GpuCheckedIdentity identity) {
        final String mode = System.getProperty("tlc.gpu.checked.fingerprint.traversal", "cursor").trim();
        if (!"cursor".equals(mode) && !"presort".equals(mode)) {
            throw new IllegalArgumentException("unknown GPU fingerprint traversal: " + mode);
        }
        final String backend = System.getProperty(SEMANTIC_BACKEND_PROPERTY, "unified").trim();
        if ("presort".equals(mode) && (profile != Profile.CHECKED_AUTO || identity == GpuCheckedIdentity.LEGACY64
                || !("unified".equalsIgnoreCase(backend) || "gpu".equalsIgnoreCase(backend)))) {
            throw new IllegalArgumentException("GPU fingerprint presort requires checked-auto GPU semantics and fp64-digest or normalized64");
        }
        return mode;
    }

    public static Profile configuredProfile() {
        final GpuCheckedIdentity identity = GpuCheckedIdentity.configured();
        final Profile profile = Profile.parse(System.getProperty(PROFILE_PROPERTY,
                Profile.LEGACY_FAST.toString()));
        identity.validate(profile, EnumSet.noneOf(Requirement.class));
        configuredTraversal(profile, identity);
        return profile;
    }

    public static boolean isCheckedAutoRequested() {
        return configuredProfile() == Profile.CHECKED_AUTO;
    }

    public static boolean isGpuSemanticBackendRequested() {
        final String value = System.getProperty(SEMANTIC_BACKEND_PROPERTY,
                "unified").trim();
        if ("unified".equalsIgnoreCase(value)) return isCheckedAutoRequested();
        if (value.isEmpty() || "host".equalsIgnoreCase(value)) return false;
        if ("gpu".equalsIgnoreCase(value)) return true;
        throw new IllegalArgumentException("unknown checked GPU semantic backend '"
                + value + "' (expected unified, host or gpu)");
    }

    public static boolean isUnifiedRequested() {
        return isCheckedAutoRequested() && "unified".equalsIgnoreCase(
                System.getProperty(SEMANTIC_BACKEND_PROPERTY, "unified").trim());
    }

    public static GpuCheckedExecutionPlan select(final ITool tool, final int initialStateCount,
            final boolean checkDeadlock, final boolean checkLiveness) {
        final Profile profile = configuredProfile();
        final EnumSet<Requirement> requirements = detectRequirements(
                tool, initialStateCount, checkDeadlock, checkLiveness);
        final GpuCheckedExecutionPlan plan = new GpuCheckedExecutionPlan(profile, requirements);
        plan.validate();
        if (Boolean.getBoolean(REPORT_PROPERTY)) {
            System.out.println(plan.describe());
        }
        return plan;
    }

    static GpuCheckedExecutionPlan forRequirements(final Profile profile,
            final EnumSet<Requirement> requirements) {
        final GpuCheckedExecutionPlan plan = new GpuCheckedExecutionPlan(profile, requirements);
        plan.validate();
        return plan;
    }

    private static EnumSet<Requirement> detectRequirements(final ITool tool, final int initialStateCount,
            final boolean checkDeadlock, final boolean checkLiveness) {
        final EnumSet<Requirement> requirements = EnumSet.noneOf(Requirement.class);
        if (initialStateCount > 1) requirements.add(Requirement.MULTIPLE_INITIAL_STATES);
        if (tool.getInvariants().length > 0) requirements.add(Requirement.INVARIANTS);
        if (tool.getImpliedActions().length > 0) requirements.add(Requirement.ACTION_PROPERTIES);
        if (tool.hasStateOrActionConstraints()) requirements.add(Requirement.STATE_OR_ACTION_CONSTRAINTS);
        if (tool.hasSymmetry()) requirements.add(Requirement.SYMMETRY);
        if (checkDeadlock) requirements.add(Requirement.DEADLOCK_CHECKING);
        if (checkLiveness) requirements.add(Requirement.LIVENESS);
        if (tool.getViewSpec() != null) requirements.add(Requirement.VIEW);
        return requirements;
    }

    private void validate() {
        if (profile == Profile.CHECKED_AUTO) {
            final EnumSet<Requirement> unsupported = requirements.clone();
            unsupported.remove(Requirement.MULTIPLE_INITIAL_STATES);
            unsupported.remove(Requirement.INVARIANTS);
            unsupported.remove(Requirement.ACTION_PROPERTIES);
            unsupported.remove(Requirement.SYMMETRY);
            unsupported.remove(Requirement.DEADLOCK_CHECKING);
            unsupported.remove(Requirement.LIVENESS);
            if (isUnifiedRequested()) unsupported.remove(Requirement.VIEW);
            if (!unsupported.isEmpty()) {
                throw new UnsupportedOperationException(
                        "GPU checked-auto execution does not yet preserve TLC semantics for: "
                        + requirementSummary(unsupported)
                        + ". Disable those checks or use legacy-fast only for historical "
                        + "performance reproduction.");
            }
        }
        if (profile == Profile.STRICT && !requirements.isEmpty()) {
            throw new UnsupportedOperationException("GPU strict execution cannot preserve TLC semantics for: "
                    + requirementSummary()
                    + ". Use the default legacy-fast profile only for historical exploration benchmarks; "
                    + "checked feature modules must be implemented before strict execution is available.");
        }
    }

    public Profile profile() {
        return profile;
    }

    public boolean usesCurrentFastPath() {
        return profile != Profile.CHECKED_AUTO;
    }

    public boolean usesCheckedPath() {
        return profile == Profile.CHECKED_AUTO;
    }

    public Set<Requirement> requirements() {
        return Collections.unmodifiableSet(requirements);
    }

    public String describe() {
        return "GPU execution plan: profile=" + profile + ", path="
                + (usesCheckedPath() ? "checked-auto" : "legacy-fast")
                + (requirements.isEmpty() ? ", additionalRequirements=none"
                        : (usesCheckedPath() ? ", enabled=" : ", uncheckedInLegacyFast=")
                                + requirementSummary());
    }

    private String requirementSummary() {
        return requirementSummary(requirements);
    }

    private static String requirementSummary(final Set<Requirement> values) {
        final StringBuilder summary = new StringBuilder();
        for (Requirement requirement : values) {
            if (summary.length() > 0) summary.append(", ");
            summary.append(requirement);
        }
        return summary.toString();
    }
}
