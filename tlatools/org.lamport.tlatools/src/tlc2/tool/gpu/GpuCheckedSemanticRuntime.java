package tlc2.tool.gpu;

/** Process-local lifecycle for the unified checked GPU backend. */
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

    private GpuCheckedSemanticRuntime() { }

    static synchronized void beginInitialization() {
        state = State.INITIALIZING;
        reason = null;
    }

    public static boolean isUnified() {
        return isActive();
    }

    static synchronized void activate() {
        if (state != State.INITIALIZING && state != State.ACTIVE) {
            throw new IllegalStateException(
                    "checked GPU semantic backend cannot activate from " + state);
        }
        state = State.ACTIVE;
        reason = null;
    }

    public static synchronized void fail(final String message) {
        if (state == State.FAILED) return;
        state = State.FAILED;
        reason = message;
    }

    static synchronized void reset() {
        state = State.INACTIVE;
        reason = null;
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
