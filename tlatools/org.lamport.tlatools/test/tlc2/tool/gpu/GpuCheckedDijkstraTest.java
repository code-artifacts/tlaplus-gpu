package tlc2.tool.gpu;

public class GpuCheckedDijkstraTest extends AbstractGpuCheckedSimpleModelTest {
    public GpuCheckedDijkstraTest() {
        super("experiment/simple/Dijkstra", "MC", "DijkstraNext",
                true, false);
    }
}
