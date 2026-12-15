package tlc2.tool.gpu;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;

import tlc2.tool.TLCState;
import tlc2.tool.impl.FastTool;
import tlc2.util.FP64;
import tlc2.value.impl.FcnRcdValue;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.IntervalValue;
import tlc2.value.impl.SetEnumValue;
import tlc2.value.impl.Value;

/** Independent host arithmetic and GPU identity regressions for the new merge. */
public final class GpuNewLegacy64Checks {
    private static final Map<String, String> LEGACY_KEYS = Map.of(
            "LegacyWitness", "c64d92f7ff0eceeb", "FunctionWitness", "3b7fde8e4dcbb316",
            "RecordWitness", "90999dde5392be01", "SetWitness", "9b9070f0e4b18722",
            "LayoutWitness", "3f2c85e2cfa5ef2a", "NestedWitness", "2bb5e97134eb992e",
            "LegacyStateMerge", "36cbf108ca0d4639");

    private static long step(final long previous, final long word) {
        return GpuLegacy64Checks.mix(previous + word);
    }

    private static long seed(final int tag, final int count) {
        return GpuLegacy64Checks.mix(GpuLegacy64Checks.GOLD ^ (tag * 0x100000001b3L)
                ^ ((long) tag << 56) ^ ((long) count << 32));
    }

    private static long intervalHash(final long low, final long high) {
        final long endpoints = high < low ? packInts(0, -1) : packInts((int) low, (int) high);
        return GpuLegacy64Checks.mix(endpoints ^ 0x3c6ef372fe94f82bL);
    }

    private static long packInts(final int first, final int second) {
        return (Integer.toUnsignedLong(first) << Integer.SIZE) | Integer.toUnsignedLong(second);
    }

    private static long mixWord(final long word) {
        final long product = word * 0x9ddfea08eb382d69L;
        return product ^ (product >>> 47);
    }

    private static long combine(final long prefix, final long word) {
        return mixWord(prefix ^ mixWord(prefix ^ word)) * 0x9ddfea08eb382d69L;
    }

    private static long containerHash(final int tag, final List<Long> items) {
        return containerHash(tag, items, new boolean[0]);
    }

    private static long containerHash(final int tag, final List<Long> items, final boolean[] integerPairs) {
        long left = 0, right = 0;
        for (int i = 0; i < items.size(); ++i) {
            final long item = items.get(i);
            left += step(0x13198a2e03707344L, item);
            final long salt = i < integerPairs.length && integerPairs[i]
                    ? 0x082efa98ec4e6c89L : 0xa4093822299f31d0L;
            right += step(salt, item);
        }
        return step(step(seed(tag, items.size()), left), right);
    }

    // Work on decoded TLC values. Sets use TLC equality and functions use TLC's
    // conversion to a mapping. The oracle has no GPU bitmap or probe table.
    private static long valueHash(final Value value) {
        if (value instanceof IntervalValue) {
            final IntervalValue interval = (IntervalValue) value;
            return intervalHash(interval.low, interval.high);
        }
        if (value instanceof SetEnumValue) {
            final SetEnumValue set = (SetEnumValue) value;
            final List<Value> distinct = new ArrayList<>();
            for (int i = 0; i < set.elems.size(); ++i) {
                final Value member = set.elems.elementAt(i);
                if (distinct.stream().noneMatch(prior -> equal(member, prior))) distinct.add(member);
            }
            if (distinct.isEmpty()) return intervalHash(0, -1);
            if (distinct.stream().allMatch(IntValue.class::isInstance)) {
                final var integers = distinct.stream().mapToInt(v -> ((IntValue) v).val).summaryStatistics();
                if (integers.getCount() == (long) integers.getMax() - integers.getMin() + 1) {
                    return intervalHash(integers.getMin(), integers.getMax());
                }
            }
            final List<Long> items = new ArrayList<>();
            for (Value member : distinct) items.add(valueHash(member));
            return containerHash(CheckedValueEncoder.TAG_SET_ENUM, items);
        }
        final Value mapping = value.toFcnRcd();
        if (mapping instanceof FcnRcdValue) {
            final FcnRcdValue function = (FcnRcdValue) mapping;
            final List<Long> items = new ArrayList<>();
            final boolean[] integerPairs = new boolean[function.values.length];
            for (int i = 0; i < function.values.length; ++i) {
                final Value key = function.intv == null ? function.domain[i] : IntValue.gen(function.intv.low + i);
                final Value child = function.values[i];
                if (key instanceof IntValue && child instanceof IntValue) {
                    final long pair = GpuLegacy64Checks.mix(packInts(((IntValue) key).val, ((IntValue) child).val)
                            ^ 0xbb67ae8584caa73bL);
                    if (function.values.length == 1) return pair;
                    integerPairs[i] = true;
                    items.add(pair);
                } else {
                    final long pair = combine(valueHash(key) ^ 0x243f6a8885a308d3L,
                            valueHash(child) ^ 0x452821e638d01377L);
                    if (function.values.length == 1) return GpuLegacy64Checks.mix(pair ^ 0x3bd39e10cb0ef593L);
                    items.add(pair);
                }
            }
            return containerHash(CheckedValueEncoder.TAG_FCN_RCD, items, integerPairs);
        }
        final var encoded = CheckedValueEncoder.encodeSemanticValue(value);
        return GpuLegacy64Checks.hash(encoded.heap, encoded.root);
    }

    private static boolean equal(final Value left, final Value right) {
        final Value leftMapping = left.toFcnRcd();
        final Value rightMapping = right.toFcnRcd();
        if (leftMapping != null && rightMapping != null) return leftMapping.equals(rightMapping);
        if (left instanceof IntervalValue && right instanceof SetEnumValue) return left.equals(right);
        if (left instanceof SetEnumValue && right instanceof IntervalValue) return right.equals(left);
        if (left.getClass() != right.getClass()) return false;
        return left.equals(right);
    }

    static long stateHash(final TLCState state) {
        final var variables = state.getVars();
        if (variables.length == 1) {
            final Value value = (Value) state.lookup(variables[0].getName());
            return GpuLegacy64Checks.mix(valueHash(value) ^ 0xa54ff53a5f1d36f1L);
        }
        if (variables.length == 2 && state.lookup(variables[0].getName()) instanceof IntValue
                && state.lookup(variables[1].getName()) instanceof IntValue) {
            final int first = ((IntValue) state.lookup(variables[0].getName())).val;
            final int second = ((IntValue) state.lookup(variables[1].getName())).val;
            return GpuLegacy64Checks.mix(packInts(first, second) ^ 0x510e527fade682d1L);
        }
        long hash = 0x6a09e667f3bcc909L ^ variables.length;
        long position = 0x9b05688c2b3e6c1fL;
        for (var variable : variables) {
            final long word = valueHash((Value) state.lookup(variable.getName()));
            hash = combine(hash, word ^ position);
            position += GpuLegacy64Checks.GOLD;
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
        final long[] keys = new long[2];
        int index = 0;
        for (TLCState state : new TLCState[] {first, second}) {
            final var encoded = CheckedValueEncoder.encodeSemanticState(state);
            final long[] roots = Arrays.stream(encoded.roots).asLongStream().toArray();
            final long oracle = stateHash(state);
            final long legacy = GpuLegacy64Checks.stateHash(encoded.heap, roots);
            keys[index] = deviceKey(encoded.heap, roots);
            require(legacy == Long.parseUnsignedLong(LEGACY_KEYS.get(name), 16), "old host key");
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

    private static void representations(final TLCState initial) {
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
        final int two = heapBuilder.object(2, 0, 2);
        final int three = heapBuilder.object(2, 0, 3);
        fixtures.root("empty-interval2", heapBuilder.object(8, 0, 0, 3, 2));
        fixtures.root("singleton2", heapBuilder.object(5, 1, 0, two));
        fixtures.root("interval22", heapBuilder.object(8, 0, 0, 2, 2));
        fixtures.root("large-interval", heapBuilder.object(8, 0, 0, 1, 1000000));
        fixtures.root("interval13", heapBuilder.object(8, 0, 0, 1, 3));
        fixtures.root("set312", heapBuilder.object(5, 3, 0, three, one, two));
        fixtures.root("set13", heapBuilder.object(5, 2, CheckedValueEncoder.SET_UNIQUE, one, three));
        fixtures.root("set113", heapBuilder.object(5, 3, 0, one, one, three));
        fixtures.root("fcn-interval3", heapBuilder.object(6, 2, 1, 3, 4, one, two));
        fixtures.root("fcn-explicit3", heapBuilder.object(6, 2, 0, three, heapBuilder.object(2, 0, 4), one, two));
        fixtures.root("fcn-nested-key", heapBuilder.object(6, 1, 0, fixtures.roots.get("tuple"), one));
        fixtures.root("fcn-nested-key2", heapBuilder.object(6, 1, 0, fixtures.roots.get("fcn-explicit"), one));
        fixtures.root("tuple-nested", heapBuilder.object(4, 1, 0, fixtures.roots.get("interval12")));
        fixtures.root("tuple-nested2", heapBuilder.object(4, 1, 0, fixtures.roots.get("set112")));

        fixtures.root("only-tuple", heapBuilder.object(5, 1, 0, fixtures.roots.get("tuple")));
        fixtures.root("only-function", heapBuilder.object(5, 1, 0, fixtures.roots.get("fcn-interval")));
        fixtures.root("tuple-and-function", heapBuilder.object(5, 2, 0,
                fixtures.roots.get("fcn-interval"), fixtures.roots.get("tuple")));
        fixtures.root("empty-set-members", heapBuilder.object(5, 3, 0,
                fixtures.roots.get("empty-set"), fixtures.roots.get("empty-interval"), fixtures.roots.get("empty-interval2")));
        fixtures.root("empty-set-member", heapBuilder.object(5, 1, 0, fixtures.roots.get("empty-set")));
        fixtures.root("empty-map-members", heapBuilder.object(5, 4, 0,
                fixtures.roots.get("empty-function"), fixtures.roots.get("empty-interval-function"),
                fixtures.roots.get("empty-tuple"), fixtures.roots.get("empty-record")));
        fixtures.root("empty-map-member", heapBuilder.object(5, 1, 0, fixtures.roots.get("empty-function")));

        final int collisionA = heapBuilder.object(2, 0, 41256);
        final int collisionB = heapBuilder.object(2, 0, 68510);
        fixtures.root("collision-distinct", heapBuilder.object(5, 2, 0, collisionA, collisionB));
        fixtures.root("collision-repeated", heapBuilder.object(5, 3, 0, collisionA, collisionB, collisionB));
        fixtures.root("collision-single", heapBuilder.object(5, 1, 0, collisionA));
        final long[] dense = new long[320];
        for (int i = 0; i < dense.length; i++) dense[i] = heapBuilder.object(2, 0, 319 - i);
        fixtures.root("large-set", heapBuilder.object(5, dense.length + 1, 0,
                java.util.stream.LongStream.concat(Arrays.stream(dense), java.util.stream.LongStream.of(dense[0])).toArray()));
        fixtures.root("large-set-range", heapBuilder.object(8, 0, 0, 0, 319));
        fixtures.root("large-set-nested", heapBuilder.object(5, 2, 0,
                fixtures.roots.get("large-set"), fixtures.roots.get("large-set-range")));
        fixtures.root("large-set-single", heapBuilder.object(5, 1, 0, fixtures.roots.get("large-set-range")));
        fixtures.root("repeated-tuple", heapBuilder.object(4, 2, 0, two, two));
        fixtures.root("repeated-interval-function", heapBuilder.object(6, 2, 1, 1, 2, two, two));
        fixtures.root("repeated-explicit-function", heapBuilder.object(6, 2, 0, one, two, two, two));

        for (int size : new int[] {64, 65}) {
            final long[] offsets = new long[size + 1];
            for (int i = 0; i < size; i++) offsets[i] = heapBuilder.object(2, 0, 4 - i);
            offsets[size] = offsets[0];
            fixtures.root("span-" + size, heapBuilder.object(5, offsets.length, 0, offsets));
            fixtures.root("range-" + size, heapBuilder.object(8, 0, 0, 5 - size, 4));
            fixtures.equal("span-" + size, "range-" + size);
        }
        final int min = fixtures.roots.get("int-min"), max = fixtures.roots.get("int-max");
        fixtures.root("single-extreme-explicit", heapBuilder.object(6, 1, 0, min, max));
        fixtures.root("single-extreme-interval", heapBuilder.object(6, 1, 1,
                Integer.MIN_VALUE, Integer.MIN_VALUE, max));
        fixtures.root("single-extreme-swapped", heapBuilder.object(6, 1, 0, max, min));
        fixtures.root("fcn-swapped-values", heapBuilder.object(6, 2, 0, one, two, three, two));
        fixtures.root("extreme-set", heapBuilder.object(5, 3, 0, min, max, max));
        fixtures.root("extreme-set2", heapBuilder.object(5, 2, 0, max, min));
        fixtures.root("extreme-range", heapBuilder.object(8, 0, 0, Integer.MIN_VALUE, Integer.MAX_VALUE));

        for (String[] pair : new String[][] {
            {"empty-set", "empty-interval2"}, {"singleton2", "interval22"}, {"interval13", "set312"},
            {"set13", "set113"}, {"fcn-interval3", "fcn-explicit3"}, {"fcn-nested-key", "fcn-nested-key2"},
            {"tuple-nested", "tuple-nested2"}, {"only-tuple", "only-function"}, {"only-tuple", "tuple-and-function"},
            {"empty-set-members", "empty-set-member"}, {"empty-map-members", "empty-map-member"},
            {"empty-tuple", "empty-record"}, {"empty-function", "empty-interval-function"},
            {"empty-tuple", "empty-function"}, {"collision-distinct", "collision-repeated"},
            {"large-set", "large-set-range"}, {"large-set-nested", "large-set-single"}, {"extreme-set", "extreme-set2"},
            {"repeated-tuple", "repeated-interval-function"}, {"repeated-tuple", "repeated-explicit-function"}
        }) fixtures.equal(pair[0], pair[1]);

        final long[] heap = heapBuilder.array();
        final long[] roots = fixtures.roots.values().stream().mapToLong(Integer::longValue).toArray();
        final long[] wide = GPUCheckedKernel.semanticValidationIdentity(heap, roots, 1, false);
        require(Arrays.equals(wide, GPUCheckedKernel.semanticValidationIdentity(heap, roots, 1, true)),
                "fixture root widths");
        final var template = CheckedValueEncoder.encodeSemanticState(initial);
        final var variable = initial.getVars()[0].getName();
        final Map<String, Value> values = new LinkedHashMap<>();
        final Map<String, Long> hashes = new LinkedHashMap<>();
        int index = 0;
        require((int) GpuLegacy64Checks.hash(heap, collisionA) == (int) GpuLegacy64Checks.hash(heap, collisionB),
                "equal 32-bit signatures in the set probe table");
        for (var entry : fixtures.roots.entrySet()) {
            final TLCState state = CheckedValueEncoder.decodeSemanticState(template, heap,
                    new int[] {entry.getValue()}, 0, 1);
            final long expected = stateHash(state);
            require(wide[index] == expected && wide[index + 1] == 0,
                    String.format("%s GPU=%016x host=%016x", entry.getKey(), wide[index], expected));
            hashes.put(entry.getKey(), expected);
            values.put(entry.getKey(), (Value) state.lookup(variable));
            index += 2;
        }
        for (String[] pair : fixtures.equal) {
            final long a = hashes.get(pair[0]), b = hashes.get(pair[1]);
            require(equal(values.get(pair[0]), values.get(pair[1])), "TLC equality " + Arrays.toString(pair));
            final int[] visited = ids(a, b);
            require(a == b && visited[0] == visited[1], Arrays.toString(pair));
        }
        for (String[] pair : new String[][] {
            {"set113", "interval13"}, {"collision-distinct", "collision-single"},
            {"empty-set", "empty-function"}, {"extreme-set", "extreme-range"}
        }) {
            final long a = hashes.get(pair[0]), b = hashes.get(pair[1]);
            final int[] visited = ids(a, b);
            require(a != b && visited[0] != visited[1], Arrays.toString(pair));
        }
        System.out.printf("PASS %d TLC-equal pairs with identical GPU keys and IDs%n", fixtures.equal.size());
        final long extremePair = hashes.get("single-extreme-explicit");
        final long intervalPair = hashes.get("single-extreme-interval");
        final int[] extremeIds = ids(extremePair, intervalPair);
        require(equal(values.get("single-extreme-explicit"), values.get("single-extreme-interval"))
                && extremePair == intervalPair && extremeIds[0] > 0 && extremeIds[0] == extremeIds[1],
                "virtual INT_MIN and explicit INT_MIN must encode alike");
        for (String[] swapped : new String[][] {
            {"single-extreme-explicit", "single-extreme-swapped"}, {"fcn-explicit", "fcn-swapped-values"}
        }) {
            final long a = hashes.get(swapped[0]), b = hashes.get(swapped[1]);
            final int[] visited = ids(a, b);
            require(!equal(values.get(swapped[0]), values.get(swapped[1])) && a != b && visited[0] != visited[1],
                    "swapping keys and values or reassigning values must change the map");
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
        final long[] boundaryKeys = {0L, 1L, Long.MAX_VALUE, Long.MIN_VALUE, -1L};
        final long[] repeated = Arrays.copyOf(boundaryKeys, 2 * boundaryKeys.length);
        System.arraycopy(boundaryKeys, 0, repeated, boundaryKeys.length, boundaryKeys.length);
        final int[] boundaryIds = ids(repeated);
        for (int i = 0; i < boundaryKeys.length; ++i) {
            require(boundaryIds[i] > 0 && boundaryIds[i] == boundaryIds[i + boundaryKeys.length], "boundary key ID");
            for (int j = 0; j < i; ++j) require(boundaryIds[i] != boundaryIds[j], "boundary keys merged");
        }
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

    private static void booleanWitnesses() {
        final var heap = new GpuLegacy64Checks.Heap();
        final int no = heap.object(1, 0, 0), yes = heap.object(1, 0, 1);
        final String[] tuples = {
            "000000000000000000000000000000000000000000000000000000000000",
            "010011110110001101111101101110100001001000000011100110001011",
        };
        final int[] roots = new int[4];
        for (int i = 0; i < 2; ++i) {
            final long[] values = tuples[i].chars().mapToLong(bit -> bit == '1' ? yes : no).toArray();
            roots[i] = heap.object(4, values.length, 0, values);
        }
        for (int i = 0; i < 2; ++i) {
            final long[] payload = new long[67];
            payload[0] = 1;
            payload[1] = 65;
            final long mask = i == 0 ? 0 : 0xbac510cf69691192L;
            for (int j = 0; j < 65; ++j) payload[2 + j] = j < 64 && ((mask >>> j) & 1L) != 0 ? yes : no;
            roots[2 + i] = heap.object(6, 65, 1, payload);
        }
        final long[] words = heap.array();
        final long[] expectedLegacy = {0xb96751662bb65d13L, 0xef188e9fb2e996edL};
        for (int i = 0; i < roots.length; i += 2) {
            require(GpuLegacy64Checks.stateHash(words, roots[i]) == expectedLegacy[i / 2]
                    && GpuLegacy64Checks.stateHash(words, roots[i + 1]) == expectedLegacy[i / 2],
                    "original boolean collision witness");
            final long left = deviceKey(words, new long[] {roots[i]});
            final long right = deviceKey(words, new long[] {roots[i + 1]});
            final int[] visited = ids(left, right, left, right);
            require(left != right && visited[0] != visited[1]
                    && visited[0] == visited[2] && visited[1] == visited[3], "boolean witness IDs");
            System.out.printf("PASS boolean witness %016x -> %016x / %016x%n", expectedLegacy[i / 2], left, right);
        }
    }

    public static void main(final String[] args) throws IOException {
        // These device oracles construct values outside the fixture's TLC state domain.
        // Exercise the generic mode-4 formula independently of model-specific encoding.
        System.setProperty("tlc.gpu.checked.finite.domain", "false");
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
            booleanWitnesses();
            representations(tool.getInitStates().first());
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
