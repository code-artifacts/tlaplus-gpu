package tlc2.tool.gpu;

import java.util.EnumSet;

/** Experimental identity selection, captured once by the execution plan. */
enum GpuCheckedIdentity {
    FP64_DIGEST("fp64-digest", 0), LEGACY64("legacy64", 1), NORMALIZED64("normalized64", 2),
    NEW_LEGACY64("new-legacy64", 4);

    static final String PROPERTY = "tlc.gpu.checked.identity";
    final String option;
    final int nativeCode;

    GpuCheckedIdentity(String option, int nativeCode) {
        this.option = option;
        this.nativeCode = nativeCode;
    }

    static GpuCheckedIdentity configured() {
        final String value = System.getProperty(PROPERTY, "fp64-digest").trim();
        if ("fp64".equals(value)) {
            throw new IllegalArgumentException("GPU single FP64 identity 'fp64' has been removed");
        }
        for (GpuCheckedIdentity identity : values()) {
            if (identity.option.equals(value)) return identity;
        }
        throw new IllegalArgumentException("unknown " + PROPERTY + "='" + value
                + "' (expected fp64-digest, legacy64, normalized64 or new-legacy64)");
    }

    void validate(GpuCheckedExecutionPlan.Profile profile,
            EnumSet<GpuCheckedExecutionPlan.Requirement> requirements) {
        if (this == FP64_DIGEST) return;
        if (profile != GpuCheckedExecutionPlan.Profile.CHECKED_AUTO
                || !"unified".equalsIgnoreCase(System.getProperty(
                        GpuCheckedExecutionPlan.SEMANTIC_BACKEND_PROPERTY, "unified").trim())) {
            throw new IllegalArgumentException(option + " requires checked-auto/unified");
        }
        if (requirements.contains(GpuCheckedExecutionPlan.Requirement.SYMMETRY)
                || requirements.contains(GpuCheckedExecutionPlan.Requirement.VIEW)) {
            throw new IllegalArgumentException(option + " does not support SYMMETRY or VIEW");
        }
        if (this == NEW_LEGACY64 && !"gpu-segmented".equalsIgnoreCase(
                System.getProperty("tlc.gpu.generic.frontier", "resident"))) {
            throw new IllegalArgumentException(option + " requires gpu-segmented");
        }
    }
}
