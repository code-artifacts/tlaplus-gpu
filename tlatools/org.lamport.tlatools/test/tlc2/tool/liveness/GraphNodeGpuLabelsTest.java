package tlc2.tool.liveness;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class GraphNodeGpuLabelsTest {
    @Test
    public void mapsGlobalGpuMasksIntoLocalGraphChecks() {
        final GraphNode node = new GraphNode(7L, -1);
        node.setCheckState((1L << 2) | (1L << 4), 2, 3);
        assertTrue(node.getCheckState(0));
        assertFalse(node.getCheckState(1));
        assertTrue(node.getCheckState(2));

        node.reserveTransitions(2);
        node.addTransition(11L, -1, 3, 2, 1L << 3, 3, 0);
        node.addTransition(12L, -1, 3, 2, 1L << 4, 3, 0);
        node.realign();

        assertEquals(2, node.succSize());
        assertTrue(node.getCheckAction(3, 2, 0, 0));
        assertFalse(node.getCheckAction(3, 2, 0, 1));
        assertFalse(node.getCheckAction(3, 2, 1, 0));
        assertTrue(node.getCheckAction(3, 2, 1, 1));
    }
}
