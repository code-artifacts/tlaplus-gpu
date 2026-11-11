package tlc2.tool.liveness;

/** Prepared multiword predicate mask; no per-edge allocation or state identity. */
final class GpuCsrActionMask {
    final long[] words;

    GpuCsrActionMask(final int[] indexes, final int offset, final int wordCount) {
        words = new long[wordCount];
        for (int index : indexes) {
            final int bit = Math.addExact(offset, index);
            if (bit < 0 || (bit >>> 6) >= wordCount) {
                throw new IllegalArgumentException("action predicate outside CSR width");
            }
            words[bit >>> 6] |= 1L << (bit & 63);
        }
    }

    GpuCsrActionMask(final GpuCsrActionMask left, final GpuCsrActionMask right) {
        words = left.words.clone();
        for (int word = 0; word < words.length; word++) words[word] |= right.words[word];
    }

    boolean matches(final GpuOffHeapCsrGraph.DirectView view, final int source,
            final int edge, final boolean self) {
        for (int word = 0; word < words.length; word++) {
            final long mask = words[word];
            if (mask == 0L) continue;
            final long labels = self ? view.selfActionWord(source, word)
                    : view.actionWord(source, edge, word);
            if ((labels & mask) != mask) return false;
        }
        return true;
    }

    void accumulate(final long[] result, final GpuOffHeapCsrGraph.DirectView view,
            final int source, final int edge, final boolean self) {
        for (int word = 0; word < words.length; word++) {
            if (words[word] == 0L) continue;
            result[word] |= self ? view.selfActionWord(source, word)
                    : view.actionWord(source, edge, word);
        }
    }

    boolean coveredBy(final long[] labels) {
        for (int word = 0; word < words.length; word++) {
            if ((labels[word] & words[word]) != words[word]) return false;
        }
        return true;
    }
}
