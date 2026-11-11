package tlc2.tool.gpu;

/**
 * Process-local lifecycle for the explicitly selected checked GPU semantics.
 *
 * <p>The distinction between initialization fallback and an execution failure
 * is deliberate.  A descriptor can be rejected before BFS starts and the
 * existing host checked-auto implementation may then be used.  Once the GPU
 * semantic backend has accepted a layer, a capacity or semantic error must be
 * reported to TLC; silently switching implementations at that point would
 * make the visited set and the reported result incomparable.</p>
 */
public final class GpuCheckedSemanticRuntime {
    public enum State {
        INACTIVE,
        INITIALIZING,
        ACTIVE,
        FALLBACK,
        FAILED
    }

    public enum FailureClass {
        NONE,
        CAPACITY,
        SEMANTIC,
        CUDA,
        PROGRAM,
        UNKNOWN
    }

    private static volatile State state = State.INACTIVE;
    private static volatile String reason;
    private static volatile boolean unified;

    private GpuCheckedSemanticRuntime() { }

    static synchronized void beginInitialization() {
        state = State.INITIALIZING;
        reason = null;
        unified = false;
    }

    static synchronized void configureUnified(final boolean enabled) {
        if (state != State.INITIALIZING) {
            throw new IllegalStateException("execution placement must be fixed before activation");
        }
        unified = enabled;
    }

    public static boolean isUnified() {
        return unified && state == State.ACTIVE;
    }

    static synchronized void activate() {
        if (state != State.INITIALIZING && state != State.ACTIVE) {
            throw new IllegalStateException(
                    "checked GPU semantic backend cannot activate from " + state);
        }
        state = State.ACTIVE;
        reason = null;
    }

    static synchronized void fallback(final String message) {
        if (state == State.ACTIVE || state == State.FAILED) {
            throw new IllegalStateException(
                    "cannot fall back after checked GPU semantic execution started");
        }
        state = State.FALLBACK;
        reason = message;
    }

    public static synchronized void fail(final String message) {
        if (state == State.FAILED) return;
        state = State.FAILED;
        reason = message;
    }

    static synchronized void reset() {
        state = State.INACTIVE;
        reason = null;
        unified = false;
    }

    /** Compatibility hook for code which only knows the old boolean API. */
    static void setActive(final boolean enabled) {
        if (enabled) {
            if (state == State.INACTIVE || state == State.FALLBACK) {
                beginInitialization();
            }
            activate();
        } else {
            reset();
        }
    }

    public static boolean isActive() {
        return state == State.ACTIVE;
    }

    public static State state() {
        return state;
    }

    public static String reason() {
        return reason;
    }

    static void requireNotFailed() {
        if (state == State.FAILED) {
            throw new IllegalStateException("checked GPU runtime is FAILED: " + reason);
        }
    }

    /** Classifies the status word returned by the checked native backend. */
    public static FailureClass classifyStatus(final long status) {
        if (status == 0L) return FailureClass.NONE;
        if (status == 1L || status == 5L || status == 6L
                || status == 8L || status == 9L || status == 12L) {
            return FailureClass.CAPACITY;
        }
        if (status == 10L || status == 11L || status == 13L) {
            return FailureClass.SEMANTIC;
        }
        if (status >= 1000L) return FailureClass.CUDA;
        if (status == 2L || status == 3L || status == 4L) {
            return FailureClass.PROGRAM;
        }
        if (status == 7L) return FailureClass.SEMANTIC;
        return FailureClass.UNKNOWN;
    }

    public static String describeStatus(final long status) {
        return "status=" + status + ", class=" + classifyStatus(status);
    }
}
