package tlc2.tool.gpu;

/** Host JNI linkage only. Does not query a CUDA device or execute a kernel. */
public final class NativeLoadProbe {
    public static void main(String[] args) {
        int version = GPUCheckedKernel.semanticVisitedLayoutVersion();
        if (version != 1) throw new AssertionError("unexpected visited ABI version " + version);
        System.out.println("HOST_JNI_LOAD_OK ABI=" + version + " GPU_EXECUTION_NOT_TESTED");
    }
}
