package tlc2.tool.gpu;

/** Run one existing JUnit method per process, with explicit failure/skip status. */
public final class GpuSharedTestMethod {
    public static void main(String[] args) throws Exception {
        org.junit.runner.Result result = new org.junit.runner.JUnitCore().run(
                org.junit.runner.Request.method(Class.forName(args[0]), args[1]));
        for (org.junit.runner.notification.Failure failure : result.getFailures())
            System.out.println(failure.getTrace());
        System.out.printf("SHARED_JUNIT tests=%d failures=%d ignored=%d%n",
                result.getRunCount(), result.getFailureCount(), result.getIgnoreCount());
        if (!result.wasSuccessful() || result.getRunCount() != 1 || result.getIgnoreCount() != 0)
            System.exit(1);
        // Standalone test JVMs must also exit after successful liveness tests:
        // TLC's shared executor can otherwise retain idle worker threads.
        System.exit(0);
    }
}
