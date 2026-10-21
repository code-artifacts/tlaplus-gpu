package tlc2.tool.gpu;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** Startup validation of the exact finite permutation group exported by TLC. */
final class GpuCheckedPermutationGroup {
    private GpuCheckedPermutationGroup() { }

    static String failure(final List<int[]> rows, final int modelCount,
            final int maximumPermutations) {
        if (rows == null || rows.isEmpty() || modelCount < 0) {
            return "symmetry group is empty or has an invalid model-value count";
        }
        if (maximumPermutations <= 0 || rows.size() > maximumPermutations) {
            return "symmetry group exceeds the checked GPU permutation capacity";
        }
        final Set<String> group = new HashSet<String>();
        for (int[] row : rows) {
            if (row == null || row.length != modelCount) {
                return "symmetry row has an invalid model-value count";
            }
            final boolean[] seen = new boolean[modelCount];
            for (int value : row) {
                if (value < 0 || value >= modelCount || seen[value]) {
                    return "symmetry mapping is not a complete bijection";
                }
                seen[value] = true;
            }
            if (!group.add(Arrays.toString(row))) return "duplicate symmetry row";
        }
        for (int model = 0; model < modelCount; model++) {
            if (rows.get(0)[model] != model) return "symmetry row zero is not identity";
        }
        final int[] composition = new int[modelCount];
        for (int[] left : rows) {
            for (int[] right : rows) {
                for (int model = 0; model < modelCount; model++) {
                    composition[model] = left[right[model]];
                }
                if (!group.contains(Arrays.toString(composition))) {
                    return "TLC symmetry mappings are not closed under composition";
                }
            }
        }
        return null;
    }
}
