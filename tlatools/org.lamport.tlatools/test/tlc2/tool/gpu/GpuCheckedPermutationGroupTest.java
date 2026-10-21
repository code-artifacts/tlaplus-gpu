package tlc2.tool.gpu;

import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import java.util.Arrays;
import java.util.Collections;

import org.junit.Test;

public class GpuCheckedPermutationGroupTest {
    @Test
    public void allSixTxPermutationsWithAFixedValueFormAGroup() {
        assertNull(GpuCheckedPermutationGroup.failure(Arrays.asList(
                new int[] { 0, 1, 2, 3 }, new int[] { 0, 1, 3, 2 },
                new int[] { 0, 2, 1, 3 }, new int[] { 0, 2, 3, 1 },
                new int[] { 0, 3, 1, 2 }, new int[] { 0, 3, 2, 1 }), 4, 256));
    }

    @Test
    public void rejectsPartialGroupEvenWhenEveryRowIsBijective() {
        assertNotNull(GpuCheckedPermutationGroup.failure(Arrays.asList(
                new int[] { 0, 1, 2 }, new int[] { 1, 2, 0 }), 3, 256));
    }

    @Test
    public void rejectsDuplicateOutOfRangeAndMissingIdentity() {
        assertNotNull(GpuCheckedPermutationGroup.failure(Arrays.asList(
                new int[] { 0, 1 }, new int[] { 0, 1 }), 2, 256));
        assertNotNull(GpuCheckedPermutationGroup.failure(Arrays.asList(
                new int[] { 0, 1 }, new int[] { 1, 2 }), 2, 256));
        assertNotNull(GpuCheckedPermutationGroup.failure(
                Collections.singletonList(new int[] { 1, 0 }), 2, 256));
    }

    @Test
    public void boundsCapacityAndAllowsNoModelValues() {
        assertNull(GpuCheckedPermutationGroup.failure(
                Collections.singletonList(new int[0]), 0, 1));
        assertNotNull(GpuCheckedPermutationGroup.failure(Arrays.asList(
                new int[] { 0, 1 }, new int[] { 1, 0 }), 2, 1));
        assertNotNull(GpuCheckedPermutationGroup.failure(
                Collections.singletonList(new int[] { 0, 0 }), 2, 256));
    }
}
