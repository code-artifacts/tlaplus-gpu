package tlc2.tool.gpu;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.util.FP64;

/** Independent host arithmetic and GPU identity regressions for the new merge. */
public final class GpuNewLegacy64Checks {
    // Each row contains the original collision key and both prototype keys.
    private static final String[][] WITNESS_KEYS = {
        {"LegacyWitness", "c64d92f7ff0eceeb", "25a95949bb383498", "06f1a71349a304dc"},
        {"FunctionWitness", "3b7fde8e4dcbb316", "f970ab4cd6a4fb3f", "18995dec2a442a11"},
        {"RecordWitness", "90999dde5392be01", "205b96c906be3273", "5b3e622722b8936f"},
        {"SetWitness", "9b9070f0e4b18722", "28e9676a7b0763d4", "2dbee98d0751901b"},
        {"LayoutWitness", "3f2c85e2cfa5ef2a", "32780c222500987b", "650322bda601fb15"},
        {"NestedWitness", "2bb5e97134eb992e", "c11f772ff8cc1b2e", "0f443c76533fc3e9"},
        {"LegacyStateMerge", "36cbf108ca0d4639", "1b7c2408ede9998b", "f97bb94417ebb13b"}
    };

    private static long step(final long previous, final long word) {
        return GpuLegacy64Checks.mix(previous + word);
    }

    private static long valueHash(final long[] heap, final int root) {
        final long header = heap[root];
        final int tag = CheckedValueEncoder.tagOf(header);
        final int count = CheckedValueEncoder.arityOf(header);
        final long seed = GpuLegacy64Checks.mix(header ^ GpuLegacy64Checks.GOLD ^ (tag * 0x100000001b3L));
        switch (tag) {
        case CheckedValueEncoder.TAG_TUPLE: {
            long value = seed;
            for (int i = 0; i < count; ++i) {
                value = step(value, valueHash(heap, (int) heap[root + 1 + i]));
            }
            return value;
        }
        case CheckedValueEncoder.TAG_FCN_RCD:
            if (CheckedValueEncoder.auxOf(header) == CheckedValueEncoder.FCN_DOMAIN_INTERVAL) {
                long value = step(step(seed, heap[root + 1]), heap[root + 2]);
                for (int i = 0; i < count; ++i) {
                    value = step(value, valueHash(heap, (int) heap[root + 3 + i]));
                }
                return value;
            }
            return unorderedHash(heap, root, tag, count, seed);
        case CheckedValueEncoder.TAG_RECORD:
        case CheckedValueEncoder.TAG_SET_ENUM:
            return unorderedHash(heap, root, tag, count, seed);
        default:
            return GpuLegacy64Checks.hash(heap, root);
        }
    }

    private static long unorderedHash(final long[] heap, final int root, final int tag,
            final int count, final long seed) {
        long sum1 = 0;
        long sum2 = 0;
        for (int i = 0; i < count; ++i) {
            final long first = heap[root + 1 + i];
            final long item;
            if (tag == CheckedValueEncoder.TAG_SET_ENUM) {
                item = valueHash(heap, (int) first);
            } else {
                final long key = tag == CheckedValueEncoder.TAG_RECORD ? first : valueHash(heap, (int) first);
                final long value = valueHash(heap, (int) heap[root + 1 + count + i]);
                item = step(step(0x243f6a8885a308d3L, key), value);
            }
            sum1 += step(0x13198a2e03707344L, item);
            sum2 += step(0xa4093822299f31d0L, item);
        }
        return step(step(seed, sum1), sum2);
    }

    private static long stateHash(final long[] heap, final long[] roots) {
        long hash = 0x6a09e667f3bcc909L ^ roots.length;
        for (long root : roots) {
            hash = step(hash, valueHash(heap, (int) root));
        }
        return hash;
    }

    private static void require(final boolean condition, final String reason) {
        GpuLegacy64Checks.need(condition, reason);
    }

    private static void rejected(final Runnable test, final String name) {
        try {
            test.run();
        } catch (IllegalArgumentException expected) {
            System.out.println("REJECTED " + name + " " + expected.getMessage());
            return;
        }
        throw new AssertionError("accepted " + name);
    }

    private static void init(final FastTool tool, final TLCState state, final int vars) {
        GpuCheckedAutoFrontier.init(1024, vars, tool, GpuCheckedExecutionPlan.select(tool, 1, true, false),
                null, null);
        GpuCheckedAutoFrontier.appendInitial(state);
        GpuCheckedAutoFrontier.appendInitial(state);
        GpuCheckedAutoFrontier.finishInitial();
        require(GpuCheckedAutoFrontier.stats()[1] == 1, "duplicate initial state");
    }

    private static long deviceKey(final long[] heap, final long[] roots) {
        final long[] key = GPUCheckedKernel.semanticValidationIdentity(heap, roots, roots.length, false);
        final long[] narrow = GPUCheckedKernel.semanticValidationIdentity(heap, roots, roots.length, true);
        require(Arrays.equals(key, narrow), "32/64-bit root mismatch");
        require(key.length == 2 && key[1] == 0, "nonzero digest");
        return key[0];
    }

    private static int[] ids(final long... keys) {
        return GPUCheckedKernel.semanticValidationVisitedIds(keys, new long[keys.length]);
    }

    private static void checkCounterexample(final Path log, final TLCState first, final TLCState second)
            throws IOException {
        final Map<Integer, long[]> objects = new LinkedHashMap<>();
        int[] source = null;
        int[] target = null;
        int heapWords = 0;
        for (String line : Files.readAllLines(log)) {
            if (!line.startsWith("GPU_WITNESS ")) continue;
            final String[] fields = line.split(" ");
            switch (fields[1]) {
            case "sourceRoots":
                source = Arrays.stream(fields, 2, fields.length).mapToInt(Integer::parseInt).toArray();
                break;
            case "targetRoots":
                target = Arrays.stream(fields, 2, fields.length).mapToInt(Integer::parseInt).toArray();
                break;
            case "object":
                final int offset = Integer.parseInt(fields[2]);
                final long[] words = Arrays.stream(fields, 3, fields.length).mapToLong(Long::parseLong).toArray();
                objects.put(offset, words);
                heapWords = Math.max(heapWords, offset + words.length);
                break;
            default:
                throw new AssertionError("Incomplete GPU witness: " + line);
            }
        }
        require(source != null && target != null, "missing witness roots");
        final long[] heap = new long[heapWords];
        objects.forEach((offset, words) -> System.arraycopy(words, 0, heap, offset, words.length));
        final var template = CheckedValueEncoder.encodeSemanticState(first);
        // Register model values or field names that first appear in the target.
        CheckedValueEncoder.encodeSemanticState(second);
        require(first.equals(CheckedValueEncoder.decodeSemanticState(template, heap, source, 0, 1)),
                "GPU source differs from the TLC initial state");
        require(second.equals(CheckedValueEncoder.decodeSemanticState(template, heap, target, 0, 2)),
                "GPU target differs from the TLC successor");
        System.out.println("PASS counterexample " + log);
    }

    private static void witness(final String name, final TLCState first, final TLCState second) {
        final boolean changed = GpuCheckedIdentity.configured() == GpuCheckedIdentity.NEW_LEGACY64;
        final String[] expected = Arrays.stream(WITNESS_KEYS).filter(row -> name.equals(row[0])).findFirst().orElseThrow();
        final long[] keys = new long[2];
        int index = 0;
        for (TLCState state : new TLCState[] {first, second}) {
            final var encoded = CheckedValueEncoder.encodeSemanticState(state);
            final long[] roots = Arrays.stream(encoded.roots).asLongStream().toArray();
            final long oracle = stateHash(encoded.heap, roots);
            final long legacy = GpuLegacy64Checks.stateHash(encoded.heap, roots);
            keys[index] = deviceKey(encoded.heap, roots);
            require(legacy == Long.parseUnsignedLong(expected[1], 16), "old host key");
            require(oracle == Long.parseUnsignedLong(expected[index + 2], 16), "original prototype");
            require(keys[index] == (changed ? oracle : legacy), "GPU oracle");
            System.out.printf("%s state=%d old=%016x oracle=%016x gpu=%016x%n",
                    name, index + 1, legacy, oracle, keys[index]);
            ++index;
        }
        final int[] visited = ids(keys[0], keys[1], keys[0], keys[1]);
        require(visited[0] == visited[2] && visited[1] == visited[3], "repeated state IDs");
        require((visited[0] != visited[1]) == changed, "unexpected witness identity");
        System.out.println("PASS " + name + " IDs " + Arrays.toString(visited));
    }

    private static void representations() {
        final var fixtures = new GpuLegacy64Checks.Fixtures();
        final var heapBuilder = fixtures.h;
        final int one = heapBuilder.object(2, 0, 1);
        fixtures.root("empty-tuple", heapBuilder.object(4, 0, 0));
        fixtures.root("empty-function", heapBuilder.object(6, 0, 0));
        fixtures.root("empty-interval-function", heapBuilder.object(6, 0, 1, 0, -1));
        fixtures.root("empty-record", heapBuilder.object(7, 0, 0));
        fixtures.root("short-tuple", heapBuilder.object(4, 1, 0, one));
        fixtures.root("nested-interval-function", heapBuilder.object(6, 1, 1, -2, -2,
                fixtures.roots.get("nested")));
        final long string = CheckedValueEncoder.registerSemanticString("gpu string");
        fixtures.root("string", heapBuilder.object(9, 0, string, string));
        fixtures.root("model-value", heapBuilder.object(3, 0, string, 3, 0));
        final long[] heap = heapBuilder.array();
        final long[] roots = fixtures.roots.values().stream().mapToLong(Integer::longValue).toArray();
        final long[] wide = GPUCheckedKernel.semanticValidationIdentity(heap, roots, 1, false);
        require(Arrays.equals(wide, GPUCheckedKernel.semanticValidationIdentity(heap, roots, 1, true)),
                "fixture root widths");
        final Map<String, Long> hashes = new LinkedHashMap<>();
        int index = 0;
        for (var entry : fixtures.roots.entrySet()) {
            final long expected = stateHash(heap, new long[] {entry.getValue()});
            require(wide[index] == expected && wide[index + 1] == 0, entry.getKey());
            hashes.put(entry.getKey(), expected);
            index += 2;
        }
        for (String[] pair : new String[][] {{"set12", "set21"}, {"record", "record-reordered"},
                {"fcn-explicit", "fcn-reordered"}}) {
            final long a = hashes.get(pair[0]), b = hashes.get(pair[1]);
            final int[] visited = ids(a, b);
            require(a == b && visited[0] == visited[1], Arrays.toString(pair));
        }

        final long first = 0L;
        long second = 1L;
        while ((GpuLegacy64Checks.mix(first) & 2047L) != (GpuLegacy64Checks.mix(second) & 2047L)) ++second;
        final long[] concurrent = new long[512];
        for (int i = 0; i < concurrent.length; ++i) {
            concurrent[i] = (i & 1) == 0 ? first : second;
        }
        final int[] visited = ids(concurrent);
        require(visited[0] > 0 && visited[1] > 0 && visited[0] != visited[1], "same bucket distinct keys");
        for (int i = 0; i < visited.length; ++i) require(visited[i] == visited[i & 1], "concurrent IDs");
        final long[] tooMany = new long[2049];
        for (int i = 0; i < tooMany.length; ++i) tooMany[i] = i;
        try {
            ids(tooMany);
            throw new AssertionError("accepted an overfull visited table");
        } catch (IllegalStateException expected) {
            require(expected.getMessage().contains("capacity"), expected.getMessage());
        }
        System.out.printf("PASS %d values, reordered containers, 512 concurrent inserts, same bucket, zero key, capacity%n",
                hashes.size());
    }

    public static void main(final String[] args) throws IOException {
        if (args.length == 0) {
            FP64.Init(80);
            GPUCheckedKernel.semanticBackendPrepare(true, 0, 1, new int[0], new long[0], new int[0],
                    new long[] {1}, new int[] {1}, new int[] {0, 0}, new char[0], FP64.getIrredPoly(),
                    20, -1, new int[0], -1, -1, -1, 0, 0, 0, 0, 0, 0);
            rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1, 3, 2), "removed prepare mode 3");
            rejected(() -> GPUCheckedKernel.semanticIdentityPrepare(1, 4, 1), "digest layout for new mode");
            rejected(() -> GPUCheckedKernel.semanticIdentityConfigure(3), "removed configure mode 3");
            final FastTool tool = GpuLegacy64Checks.tool("gpu_generic_tests", "GGpuSharedChecks", "GGpuSharedCapacity");
            init(tool, tool.getInitStates().first(), 1);
            final long[] layout = GPUCheckedKernel.semanticVisitedLayout(1);
            require(layout[2] == 4 && layout[3] == 2 && layout[10] == 0 && layout[15] == 0,
                    "new visited must have one key and no digest plane");
            representations();
        } else {
            final Path spec = Path.of(args[0]).toAbsolutePath();
            final String name = spec.getFileName().toString().replace(".tla", "");
            final FastTool tool = GpuLegacy64Checks.tool(spec.getParent().toString(), name, "Witness");
            final TLCState first = tool.getInitStates().first();
            final TLCState second = tool.getNextStates(tool.getActions()[0], first).first();
            require(!first.equals(second), "different witness states");
            if (args.length == 2) {
                checkCounterexample(Path.of(args[1]), first, second);
                return;
            }
            init(tool, first, first.getVars().length);
            witness(name, first, second);
        }
    }
}
