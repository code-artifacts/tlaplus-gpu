package tlc2.tool.gpu;

import java.nio.file.Files;
import java.nio.file.Paths;

/** Bounded diagnostic entry; records the library mapping and delegates to the existing value oracle. */
public final class FocusedProfileDriver {
    public static void main(String[] args) throws Exception {
        if (!args[0].equals("cpu")) {
            System.out.println("FOCUSED_ABI " + GPUCheckedKernel.semanticVisitedLayoutVersion());
            for (String line : Files.readAllLines(Paths.get("/proc/self/maps"))) {
                if (line.contains("libtlc_gpu_checked_semantic.so"))
                    System.out.println("FOCUSED_LIBRARY_MAP " + line);
            }
        }
        GpuCurrentFrontierOracle.main(args);
        System.exit(0);
    }
}
