package tlc2.tool.liveness;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import tlc2.tool.gpu.GpuCsrCycleFilter;
import tlc2.tool.gpu.GpuCheckedSemanticRuntime;

/** Checks TLC's error models on one shared CSR, with implicit tableau edges. */
final class GpuDirectLiveCheck {
    enum Result { NO_ERROR, VIOLATION, GPU_SEMANTIC_VIOLATION, UNSUPPORTED }

    private static volatile Witness gpuSemanticWitness;

    static final class Witness {
        final int checker;
        final int errorModel;
        final int prefixLength;
        final int cycleLength;
        final int tableauNode;
        final int[] stableIds;
        final long[] fingerprints;

        Witness(final int checker, final int errorModel,
                final int[] packet,
                final GpuOffHeapCsrGraph.DirectView view) {
            if (packet == null || packet.length < 4 || packet[0] != 1
                    || packet[1] <= 0 || packet[2] <= 1 || packet[3] < 0
                    || 4L + packet[1] + packet[2] != packet.length) {
                throw new IllegalStateException("invalid GPU semantic witness header");
            }
            this.checker = checker;
            this.errorModel = errorModel;
            this.prefixLength = packet[1];
            this.cycleLength = packet[2];
            this.tableauNode = packet[3];
            final int[] vertices = Arrays.copyOfRange(packet, 4,
                    packet.length);
            this.stableIds = new int[vertices.length];
            this.fingerprints = new long[vertices.length];
            for (int index = 0; index < vertices.length; index++) {
                final int vertex = vertices[index];
                if (!view.contains(vertex)) {
                    throw new IllegalStateException(
                            "GPU semantic witness references unknown dense vertex "
                            + vertex);
                }
                stableIds[index] = view.stableId(vertex);
                fingerprints[index] = view.sourceFingerprint(vertex);
            }
        }
    }

    static Witness consumeGpuSemanticWitness() {
        final Witness witness = gpuSemanticWitness;
        gpuSemanticWitness = null;
        return witness;
    }

    private GpuDirectLiveCheck() { }

    static boolean useGpuScc(final boolean active, final boolean unified) {
        if (!active) return false;
        if (!unified) return true;
        final String placement = System.getProperty("tlc.gpu.checked.live.scc", "auto");
        if ("gpu".equalsIgnoreCase(placement)) return true;
        if ("cpu".equalsIgnoreCase(placement) || "auto".equalsIgnoreCase(placement)) return false;
        throw new IllegalArgumentException("live.scc must be auto, cpu or gpu");
    }

    static boolean useGpuTrim(final boolean unified, final boolean gpuScc) {
        if (!unified) return true;
        final String placement = System.getProperty("tlc.gpu.checked.live.trim", "auto");
        if ("gpu".equalsIgnoreCase(placement)) return true;
        if ("cpu".equalsIgnoreCase(placement)) return false;
        if ("auto".equalsIgnoreCase(placement)) return gpuScc;
        throw new IllegalArgumentException("live.trim must be auto, cpu or gpu");
    }

    static Result check(final GpuOffHeapCsrGraph graph,
            final OrderOfSolution[] solutions) {
        return check(graph, solutions, 0L);
    }

    static Result check(final GpuOffHeapCsrGraph graph,
            final OrderOfSolution[] solutions, final long provenFalseActions) {
        if (!Boolean.parseBoolean(System.getProperty(
                "tlc.gpu.checked.live.direct", "true"))
                || graph == null || solutions == null || solutions.length == 0) {
            return unsupported("direct checking disabled or no graph/branches");
        }
        final long started = System.nanoTime();
        final long budget = Long.getLong("tlc.gpu.checked.live.direct.max.bytes",
                Math.min(1L << 30, Runtime.getRuntime().maxMemory() / 3));
        // Account for the dense view before allocating it. Native IDs can be sparse.
        if (budget <= 0L || graph.sourceCount() * 8L > budget
                || graph.edgeCount() > Integer.MAX_VALUE - 1L) {
            return unsupported("dense index or edge count exceeds configured capacity");
        }
        final GpuOffHeapCsrGraph.DirectView view = graph.directView(budget);
        if (view == null) return unsupported("stable-ID index exceeds memory budget");
        final int[] actionOffsets = graph.checkerActionOffsets();
        final int[] stateOffsets = graph.checkerStateOffsets();
        if (actionOffsets.length != solutions.length + 1
                || stateOffsets.length != solutions.length + 1) {
            return unsupported("label offsets do not match TLC branches");
        }
        for (int checker = 0; checker < solutions.length; checker++) {
            if (!valid(solutions[checker], actionOffsets, stateOffsets, checker)
                    || (solutions[checker].hasTableau()
                        && (graph.tableauNodeMasks(checker) == null
                            || graph.tableauNodeMasks(checker).length
                                != solutions[checker].getTableau().size()))) {
                return unsupported("tableau, promises or labels exceed supported layout");
            }
        }
        final boolean wide = graph.actionWordCount() > 1;
        if (wide && (useGpuScc(true, true) || useGpuTrim(true, useGpuScc(true, true)))) {
            return unsupported("multiword CSR currently supports CPU SCC/trim only; GPU placement was requested");
        }
        long candidateVisits = 0L;
        int discharged = 0;
        int emptyTableaux = 0;
        try (CycleFilter filter = new CycleFilter(view, budget, wide)) {
            boolean gpuSemantic = filter.gpu != null && useGpuScc(
                    GpuCheckedSemanticRuntime.isActive(), GpuCheckedSemanticRuntime.isUnified());
            if (GpuCheckedSemanticRuntime.isActive() && !GpuCheckedSemanticRuntime.isUnified()
                    && !gpuSemantic) {
                return unsupported("GPU semantic liveness workspace is unavailable");
            }
            for (int checker = 0; checker < solutions.length; checker++) {
                final OrderOfSolution solution = solutions[checker];
                if (solution.hasTableau() && solution.getTableau().size() == 0) {
                    emptyTableaux++;
                    continue;
                }
                final Tableau tableau = new Tableau(solution,
                        graph.tableauNodeMasks(checker));
                long[] reachable = null;
                int errorModel = 0;
                for (PossibleErrorModel pem : solution.getPems()) {
                    final int currentErrorModel = errorModel++;
                    final GpuCsrActionMask wideEA = wide ? new GpuCsrActionMask(
                            pem.EAAction, actionOffsets[checker], graph.actionWordCount()) : null;
                    final GpuCsrActionMask wideAA = wide ? new GpuCsrActionMask(
                            pem.AEAction, actionOffsets[checker], graph.actionWordCount()) : null;
                    final long ea = wide ? 0L : mask(pem.EAAction, actionOffsets[checker]);
                    final long aa = wide ? 0L : mask(pem.AEAction, actionOffsets[checker]);
                    final long as = mask(pem.AEState, stateOffsets[checker]);
                    // The legacy optimization names predicates in the first word only.
                    // High words are never inferred false from a wrapped bit index.
                    if (((wide ? wideEA.words[0] | wideAA.words[0] : ea | aa)
                            & provenFalseActions) != 0L) {
                        discharged++;
                        continue;
                    }
                    if (gpuSemantic) {
                        final int[] witness = filter.gpu.acceptingCycle(
                                tableau.initialCount, tableau.nextOffsets,
                                tableau.nextTargets, tableau.consistency,
                                tableau.promises, tableau.allPromises,
                                ea, aa, as, Integer.getInteger(
                                        "tlc.gpu.checked.live.gpu.max.witness.states",
                                        1048576));
                        if (witness == null) {
                            if (!GpuCheckedSemanticRuntime.isUnified()) {
                                return unsupported("GPU semantic SCC/tableau workspace or witness capacity exceeded");
                            }
                            // SCC placement may change; graph identity and label ownership do not.
                            gpuSemantic = false;
                        } else if (witness.length == 0
                                || (witness[0] != 0 && witness[0] != 1)
                                || (witness[0] == 0 && witness.length != 1)) {
                            return unsupported("invalid GPU semantic SCC result header");
                        } else if (witness[0] == 1) {
                            gpuSemanticWitness = new Witness(checker,
                                    currentErrorModel, witness, view);
                            System.out.println("GPU semantic liveness: accepting SCC "
                                    + "and lasso recovered on device, checker="
                                    + checker + ", prefixStates=" + witness[1]
                                    + ", cycleStates=" + witness[2]);
                            return Result.GPU_SEMANTIC_VIOLATION;
                        } else {
                            discharged++;
                            continue;
                        }
                    }
                    final int[] candidates = wide ? filter.candidates(wideEA, wideAA, as)
                            : filter.candidates(ea, aa, as);
                    candidateVisits += candidates.length;
                    if (candidates.length == 0) continue;
                    final long slots = (long) candidates.length * tableau.width;
                    final long bytes = filter.residentBytes()
                            + (view.vertexCount() + 1L) * 25L
                            + slots * 36L + candidates.length * 4L;
                    if (slots >= Integer.MAX_VALUE - 1L || bytes > budget) {
                        return unsupported("candidate product exceeds memory budget");
                    }
                    final Product product = new Product(view, tableau,
                            candidates, ea, aa, as, wideEA, wideAA);
                    // An unreachable accepting SCC is harmless. Checking this
                    // superset first avoids a full prefix traversal on success.
                    if (!acceptingScc(product)) continue;
                    if (reachable == null) reachable = reach(view, tableau);
                    product.reachable = reachable;
                    if (acceptingScc(product)) return Result.VIOLATION;
                }
            }
            System.out.println("GPU CSR direct liveness: vertices="
                    + view.vertexCount() + ", edges=" + view.edgeCount()
                    + ", branches=" + solutions.length
                    + ", actionWords=" + graph.actionWordCount()
                    + ", emptyTableaux=" + emptyTableaux
                    + ", dischargedPEMs=" + discharged
                    + ", candidateVisits=" + candidateVisits
                    + ", trim=" + (filter.gpu != null ? "gpu" : "cpu")
                    + ", scc=" + (gpuSemantic ? "gpu" : "cpu")
                    + ", seconds=" + (System.nanoTime() - started) / 1.0e9);
            return Result.NO_ERROR;
        } catch (CapacityExceeded capacity) {
            return unsupported("CPU cyclic-core workspace exceeds memory budget");
        }
    }

    private static Result unsupported(final String reason) {
        if (GpuCheckedSemanticRuntime.isActive()) {
            final String message = "active GPU semantic liveness failed: " + reason;
            GpuCheckedSemanticRuntime.fail(message);
            throw new IllegalStateException(message);
        }
        System.out.println("GPU CSR direct liveness fallback: " + reason);
        return Result.UNSUPPORTED;
    }

    private static boolean valid(final OrderOfSolution solution,
            final int[] actions, final int[] states, final int checker) {
        if (solution == null || solution.getPems() == null
                || solution.getPromises().length > Long.SIZE
                || actions[checker] < 0 || actions[checker + 1] < actions[checker]
                || states[checker] < 0 || states[checker + 1] > Long.SIZE
                || actions[checker + 1] - actions[checker]
                    != solution.getCheckAction().length
                || states[checker + 1] - states[checker]
                    < solution.getCheckState().length) return false;
        if (solution.hasTableau() && solution.getTableau().size() > Long.SIZE) return false;
        if (!solution.hasTableau() && solution.getPromises().length != 0) return false;
        for (PossibleErrorModel pem : solution.getPems()) {
            if (pem == null || !indexes(pem.EAAction, solution.getCheckAction().length)
                    || !indexes(pem.AEAction, solution.getCheckAction().length)
                    || !indexes(pem.AEState, solution.getCheckState().length)) return false;
        }
        return true;
    }

    private static boolean indexes(final int[] indexes, final int count) {
        if (indexes == null) return false;
        for (int index : indexes) if (index < 0 || index >= count) return false;
        return true;
    }

    private static long mask(final int[] indexes, final int offset) {
        long mask = 0L;
        for (int index : indexes) mask |= 1L << (offset + index);
        return mask;
    }

    private static boolean matches(final long labels, final long mask) {
        return (labels & mask) == mask;
    }

    private static int target(final GpuOffHeapCsrGraph.DirectView view,
            final int source, final int edge) {
        final int target = view.targetId(source, edge);
        if (!view.contains(target)) throw new IllegalStateException(
                "GPU CSR target has no source row (source=" + source + ")");
        return target;
    }

    private static final class Tableau {
        final int width;
        final int initialCount;
        final int[][] next;
        final long[] nextMasks;
        final long[] consistency;
        final long[] promises;
        final long allPromises;
        final int[] nextOffsets;
        final int[] nextTargets;

        Tableau(final OrderOfSolution solution, final long[] masks) {
            final TBGraph graph = solution.getTableau();
            width = graph == null ? 1 : graph.size();
            initialCount = graph == null ? 1 : graph.getInitCnt();
            consistency = graph == null ? new long[] { 0L } : masks;
            next = new int[width][];
            nextOffsets = new int[width + 1];
            nextMasks = new long[width];
            promises = new long[width];
            final int promiseCount = solution.getPromises().length;
            allPromises = promiseCount == Long.SIZE ? -1L : (1L << promiseCount) - 1L;
            for (int q = 0; q < width; q++) {
                final TBGraphNode node = graph == null ? null : graph.getNode(q);
                next[q] = new int[node == null ? 1 : node.nextSize()];
                nextOffsets[q + 1] = nextOffsets[q] + next[q].length;
                for (int i = 0; i < next[q].length; i++) {
                    next[q][i] = node == null ? 0 : node.nextAt(i).getIndex();
                    nextMasks[q] |= 1L << next[q][i];
                }
                for (int p = 0; p < promiseCount; p++) {
                    if (node.getPar().isFulfilling(solution.getPromises()[p])) {
                        promises[q] |= 1L << p;
                    }
                }
            }
            nextTargets = new int[nextOffsets[width]];
            for (int q = 0; q < width; q++) {
                System.arraycopy(next[q], 0, nextTargets, nextOffsets[q],
                        next[q].length);
            }
        }

        long consistent(final long labels, long candidates) {
            long result = 0L;
            while (candidates != 0L) {
                final int q = Long.numberOfTrailingZeros(candidates);
                candidates &= candidates - 1L;
                if (matches(labels, consistency[q])) result |= 1L << q;
            }
            return result;
        }
    }

    /** Full-prefix reachability deliberately ignores recurrent EA/fairness filters. */
    private static long[] reach(final GpuOffHeapCsrGraph.DirectView view,
            final Tableau tableau) {
        final int count = view.vertexCount();
        final long[] reached = new long[count + 1];
        final long[] propagated = new long[count + 1];
        final boolean[] queued = new boolean[count + 1];
        final int[] queue = new int[count + 1];
        final long init = tableau.initialCount == Long.SIZE ? -1L
                : (1L << tableau.initialCount) - 1L;
        int head = 0, tail = 0;
        for (int vertex = 1; vertex <= count; vertex++) {
            if (!view.isInitial(vertex)) continue;
            reached[vertex] = tableau.consistent(view.sourceStateLabels(vertex), init);
            if (reached[vertex] != 0L) {
                queue[tail++] = vertex;
                queued[vertex] = true;
            }
        }
        while (head != tail) {
            final int source = queue[head];
            head = (head + 1) % queue.length;
            queued[source] = false;
            long newlyReached = reached[source] & ~propagated[source];
            propagated[source] = reached[source];
            long next = 0L;
            while (newlyReached != 0L) {
                final int q = Long.numberOfTrailingZeros(newlyReached);
                newlyReached &= newlyReached - 1L;
                next |= tableau.nextMasks[q];
            }
            final int first = view.edgeFirst(source), limit = view.edgeLimit(source);
            for (int edge = first; edge <= limit; edge++) {
                if (edge == limit && !view.hasSelfLoop(source)) break;
                final int target = edge == limit ? source : target(view, source, edge);
                final long bits = tableau.consistent(view.sourceStateLabels(target), next);
                if ((bits & ~reached[target]) == 0L) continue;
                reached[target] |= bits;
                if (!queued[target]) {
                    queue[tail] = target;
                    tail = (tail + 1) % queue.length;
                    queued[target] = true;
                }
            }
        }
        return reached;
    }

    private static final class Product {
        final GpuOffHeapCsrGraph.DirectView view;
        final Tableau tableau;
        final int[] candidates, candidateOf;
        final int size;
        final long ea, aa, as;
        final GpuCsrActionMask wideEA, wideAA;
        long[] reachable;

        Product(final GpuOffHeapCsrGraph.DirectView view, final Tableau tableau,
                final int[] candidates, final long ea, final long aa, final long as,
                final GpuCsrActionMask wideEA, final GpuCsrActionMask wideAA) {
            this.view = view;
            this.tableau = tableau;
            this.candidates = candidates;
            candidateOf = new int[view.vertexCount() + 1];
            for (int i = 0; i < candidates.length; i++) candidateOf[candidates[i]] = i + 1;
            size = candidates.length * tableau.width;
            this.ea = ea;
            this.aa = aa;
            this.as = as;
            this.wideEA = wideEA;
            this.wideAA = wideAA;
        }

        int base(final int slot) { return candidates[(slot - 1) / tableau.width]; }
        int q(final int slot) { return (slot - 1) % tableau.width; }
        boolean enabled(final int slot) {
            final int base = base(slot), q = q(slot);
            return matches(view.sourceStateLabels(base), tableau.consistency[q])
                    && (reachable == null || (reachable[base] & (1L << q)) != 0L);
        }
        long limit(final int slot) {
            final int base = base(slot);
            return ((long) view.edgeLimit(base) - view.edgeFirst(base)
                    + (view.hasSelfLoop(base) ? 1L : 0L)) * tableau.next[q(slot)].length;
        }
        long actions(final int slot, final long ordinal) {
            final int base = base(slot);
            final int edge = view.edgeFirst(base)
                    + (int) (ordinal / tableau.next[q(slot)].length);
            return edge == view.edgeLimit(base) ? view.selfActionLabels(base)
                    : view.actionLabels(base, edge);
        }
        int successor(final int slot, final long ordinal) {
            if (wideEA == null) {
                if (!matches(actions(slot, ordinal), ea)) return 0;
            } else {
                final int base = base(slot);
                final int edge = view.edgeFirst(base)
                        + (int) (ordinal / tableau.next[q(slot)].length);
                if (!wideEA.matches(view, base, edge, edge == view.edgeLimit(base))) return 0;
            }
            final int base = base(slot), q = q(slot);
            final int edge = view.edgeFirst(base) + (int) (ordinal / tableau.next[q].length);
            final int target = edge == view.edgeLimit(base) ? base : target(view, base, edge);
            final int candidate = candidateOf[target];
            if (candidate == 0) return 0;
            final int nextQ = tableau.next[q][(int) (ordinal % tableau.next[q].length)];
            final int next = (candidate - 1) * tableau.width + nextQ + 1;
            return enabled(next) ? next : 0;
        }
    }

    /** Iterative Tarjan; only candidate product vertices have SCC workspace. */
    private static boolean acceptingScc(final Product graph) {
        final int count = graph.size;
        final int[] index = new int[count + 1], low = new int[count + 1];
        final boolean[] onStack = new boolean[count + 1];
        final int[] stack = new int[count], frames = new int[count];
        final long[] cursors = new long[count];
        final int[] members = new int[count], stamp = new int[count + 1];
        final long[] wideActions = graph.wideAA == null ? null : new long[graph.wideAA.words.length];
        int top = 0, depth = 0, serial = 0, component = 0;
        for (int root = 1; root <= count; root++) {
            if (index[root] != 0 || !graph.enabled(root)) continue;
            index[root] = low[root] = ++serial;
            onStack[root] = true;
            stack[top++] = root;
            frames[depth] = root;
            cursors[depth++] = 0L;
            while (depth > 0) {
                final int frame = depth - 1, vertex = frames[frame];
                if (cursors[frame] < graph.limit(vertex)) {
                    final int next = graph.successor(vertex, cursors[frame]++);
                    if (next == 0) continue;
                    if (index[next] == 0) {
                        index[next] = low[next] = ++serial;
                        onStack[next] = true;
                        stack[top++] = next;
                        frames[depth] = next;
                        cursors[depth++] = 0L;
                    } else if (onStack[next]) low[vertex] = Math.min(low[vertex], index[next]);
                    continue;
                }
                depth--;
                if (depth > 0) {
                    final int parent = frames[depth - 1];
                    low[parent] = Math.min(low[parent], low[vertex]);
                }
                if (low[vertex] != index[vertex]) continue;
                int size = 0, member;
                do {
                    member = stack[--top];
                    onStack[member] = false;
                    members[size++] = member;
                    stamp[member] = component + 1;
                } while (member != vertex);
                component++;
                boolean cycle = size > 1;
                long states = 0L, actions = 0L, promises = 0L;
                if (wideActions != null) Arrays.fill(wideActions, 0L);
                for (int i = 0; i < size; i++) {
                    final int source = members[i];
                    states |= graph.view.sourceStateLabels(graph.base(source));
                    promises |= graph.tableau.promises[graph.q(source)];
                    final long limit = graph.limit(source);
                    for (long edge = 0; edge < limit; edge++) {
                        final int next = graph.successor(source, edge);
                        if (next != 0 && stamp[next] == component) {
                            if (wideActions == null) actions |= graph.actions(source, edge);
                            else {
                                final int base = graph.base(source);
                                final int ordinary = graph.view.edgeFirst(base)
                                        + (int) (edge / graph.tableau.next[graph.q(source)].length);
                                graph.wideAA.accumulate(wideActions, graph.view, base,
                                        ordinary, ordinary == graph.view.edgeLimit(base));
                            }
                            if (next == source) cycle = true;
                        }
                    }
                }
                if (cycle && matches(states, graph.as) && (wideActions == null ? matches(actions, graph.aa)
                        : graph.wideAA.coveredBy(wideActions))
                        && matches(promises, graph.tableau.allPromises)) return true;
            }
        }
        return false;
    }

    private static final class CapacityExceeded extends RuntimeException {
        private static final long serialVersionUID = 1L;
    }

    /** GPU trims when capacity permits; the linear CPU algorithm is equivalent. */
    private static final class CycleFilter implements AutoCloseable {
        final GpuOffHeapCsrGraph.DirectView view;
        final long budget;
        final GpuCsrCycleFilter gpu;
        int[] incomingOffsets, incomingSources, incomingEdges;

        CycleFilter(final GpuOffHeapCsrGraph.DirectView view, final long budget, final boolean wide) {
            this.view = view;
            this.budget = budget;
            final boolean gpuScc = useGpuScc(GpuCheckedSemanticRuntime.isActive(),
                    GpuCheckedSemanticRuntime.isUnified());
            gpu = !wide && (gpuScc || useGpuTrim(GpuCheckedSemanticRuntime.isUnified(), gpuScc))
                    ? GpuCsrCycleFilter.open(view.vertexCount(), (int) view.edgeCount()) : null;
            if (gpu != null) {
                try { upload(); } catch (RuntimeException | Error failure) {
                    gpu.close();
                    throw failure;
                }
            }
        }

        long residentBytes() {
            return view.residentBytes()
                    + (incomingOffsets == null ? 0L
                        : (view.vertexCount() + 2L) * 4L + view.edgeCount() * 8L);
        }

        private void upload() {
            final ByteBuffer rows = ByteBuffer.allocateDirect(32768 * 32)
                    .order(ByteOrder.nativeOrder());
            final ByteBuffer edges = ByteBuffer.allocateDirect(65536 * 16)
                    .order(ByteOrder.nativeOrder());
            int rowBatch = 0, edgeBatch = 0, rowFirst = 0, edgeFirst = 0, total = 0;
            for (int source = 1; source <= view.vertexCount(); source++) {
                final int first = view.edgeFirst(source), limit = view.edgeLimit(source);
                final int position = rowBatch++ * 32;
                rows.putInt(position, total);
                rows.putInt(position + 4, total + limit - first);
                rows.putLong(position + 8, view.sourceStateLabels(source));
                rows.putLong(position + 16, view.selfActionLabels(source));
                rows.putInt(position + 24, view.hasSelfLoop(source) ? 1 : 0);
                rows.putInt(position + 28, view.isInitial(source) ? 1 : 0);
                for (int edge = first; edge < limit; edge++) {
                    final int offset = edgeBatch++ * 16;
                    edges.putInt(offset, target(view, source, edge) - 1);
                    edges.putLong(offset + 8, view.actionLabels(source, edge));
                    total++;
                    if (edgeBatch == 65536) {
                        gpu.uploadEdges(edgeFirst, edgeBatch, edges);
                        edgeFirst = total;
                        edgeBatch = 0;
                    }
                }
                if (rowBatch == 32768) {
                    gpu.uploadRows(rowFirst, rowBatch, rows);
                    rowFirst = source;
                    rowBatch = 0;
                }
            }
            if (rowBatch != 0) gpu.uploadRows(rowFirst, rowBatch, rows);
            if (edgeBatch != 0) gpu.uploadEdges(edgeFirst, edgeBatch, edges);
            if (total != view.edgeCount()) throw new IllegalStateException("CSR edge count mismatch");
            gpu.finishUpload();
        }

        private void reverse() {
            if (incomingOffsets != null) return;
            final int n = view.vertexCount();
            if (residentBytes() + (n + 2L) * 26L + view.edgeCount() * 8L > budget) {
                throw new CapacityExceeded();
            }
            incomingOffsets = new int[n + 2];
            incomingSources = new int[(int) view.edgeCount()];
            incomingEdges = new int[incomingSources.length];
            for (int source = 1; source <= n; source++) {
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    incomingOffsets[target(view, source, edge) + 1]++;
                }
            }
            for (int vertex = 1; vertex <= n; vertex++) {
                incomingOffsets[vertex + 1] += incomingOffsets[vertex];
            }
            final int[] cursor = incomingOffsets.clone();
            for (int source = 1; source <= n; source++) {
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    final int position = cursor[target(view, source, edge)]++;
                    incomingSources[position] = source;
                    incomingEdges[position] = edge;
                }
            }
        }

        int[] candidates(final long ea, final long aa, final long as) {
            if (gpu != null) return gpu.candidates(ea, aa, as);
            reverse();
            final int n = view.vertexCount();
            final int[] in = new int[n + 1], out = new int[n + 1], queue = new int[n];
            final boolean[] active = new boolean[n + 1], protect = new boolean[n + 1];
            Arrays.fill(active, true);
            for (int source = 1; source <= n; source++) {
                protect[source] = view.hasSelfLoop(source)
                        && matches(view.selfActionLabels(source), ea | aa)
                        && matches(view.sourceStateLabels(source), as);
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    final int target = target(view, source, edge);
                    if (source == target || !matches(view.actionLabels(source, edge), ea)) continue;
                    out[source]++;
                    in[target]++;
                }
            }
            int head = 0, tail = 0;
            for (int vertex = 1; vertex <= n; vertex++) {
                if (!protect[vertex] && (in[vertex] == 0 || out[vertex] == 0)) {
                    active[vertex] = false;
                    queue[tail++] = vertex;
                }
            }
            while (head < tail) {
                final int source = queue[head++];
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    final int target = target(view, source, edge);
                    if (source != target && matches(view.actionLabels(source, edge), ea)
                            && --in[target] == 0 && active[target] && !protect[target]) {
                        active[target] = false;
                        queue[tail++] = target;
                    }
                }
                for (int edge = incomingOffsets[source]; edge < incomingOffsets[source + 1]; edge++) {
                    final int predecessor = incomingSources[edge];
                    if (predecessor != source
                            && matches(view.actionLabels(predecessor, incomingEdges[edge]), ea)
                            && --out[predecessor] == 0 && active[predecessor] && !protect[predecessor]) {
                        active[predecessor] = false;
                        queue[tail++] = predecessor;
                    }
                }
            }
            final int[] candidates = new int[n - tail];
            int next = 0;
            for (int vertex = 1; vertex <= n; vertex++) {
                if (active[vertex]) candidates[next++] = vertex;
            }
            return candidates;
        }

        int[] candidates(final GpuCsrActionMask ea, final GpuCsrActionMask aa, final long as) {
            final GpuCsrActionMask protectMask = new GpuCsrActionMask(ea, aa);
            reverse();
            final int n = view.vertexCount();
            final int[] in = new int[n + 1], out = new int[n + 1], queue = new int[n];
            final boolean[] active = new boolean[n + 1], protect = new boolean[n + 1];
            Arrays.fill(active, true);
            for (int source = 1; source <= n; source++) {
                protect[source] = view.hasSelfLoop(source)
                        && protectMask.matches(view, source, 0, true)
                        && matches(view.sourceStateLabels(source), as);
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    final int target = target(view, source, edge);
                    if (source == target || !ea.matches(view, source, edge, false)) continue;
                    out[source]++;
                    in[target]++;
                }
            }
            int head = 0, tail = 0;
            for (int vertex = 1; vertex <= n; vertex++) {
                if (!protect[vertex] && (in[vertex] == 0 || out[vertex] == 0)) {
                    active[vertex] = false;
                    queue[tail++] = vertex;
                }
            }
            while (head < tail) {
                final int source = queue[head++];
                for (int edge = view.edgeFirst(source); edge < view.edgeLimit(source); edge++) {
                    final int target = target(view, source, edge);
                    if (source != target && ea.matches(view, source, edge, false)
                            && --in[target] == 0 && active[target] && !protect[target]) {
                        active[target] = false;
                        queue[tail++] = target;
                    }
                }
                for (int edge = incomingOffsets[source]; edge < incomingOffsets[source + 1]; edge++) {
                    final int predecessor = incomingSources[edge];
                    if (predecessor != source
                            && ea.matches(view, predecessor, incomingEdges[edge], false)
                            && --out[predecessor] == 0 && active[predecessor] && !protect[predecessor]) {
                        active[predecessor] = false;
                        queue[tail++] = predecessor;
                    }
                }
            }
            final int[] candidates = new int[n - tail];
            int next = 0;
            for (int vertex = 1; vertex <= n; vertex++) {
                if (active[vertex]) candidates[next++] = vertex;
            }
            return candidates;
        }

        @Override public void close() { if (gpu != null) gpu.close(); }
    }
}
