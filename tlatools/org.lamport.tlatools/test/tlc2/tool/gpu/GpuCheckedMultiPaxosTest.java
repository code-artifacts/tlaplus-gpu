package tlc2.tool.gpu;

public class GpuCheckedMultiPaxosTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedMultiPaxosTest() {
        super("experiment/simple/MultiPaxos-SMR", "MultiPaxos_MC",
                "MultiPaxosNext", false, false);
    }
}
