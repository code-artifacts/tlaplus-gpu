package tlc2.tool.gpu;

public class GpuCheckedKVsnapTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedKVsnapTest() {
        super("experiment/simple/KVStore", "MCKVsnap", "KVsnapNext",
                false, false);
    }
}
