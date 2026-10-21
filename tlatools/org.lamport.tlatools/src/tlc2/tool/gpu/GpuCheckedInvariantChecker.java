package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Hashtable;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import tla2sany.explorer.ExploreNode;
import tla2sany.explorer.ExplorerVisitor;
import tla2sany.semantic.ASTConstants;
import tla2sany.semantic.LevelNode;
import tla2sany.semantic.OpApplNode;
import tla2sany.semantic.OpArgNode;
import tla2sany.semantic.OpDeclNode;
import tla2sany.semantic.SymbolNode;
import tlc2.module.FiniteSets;
import tlc2.module.Integers;
import tlc2.module.Naturals;
import tlc2.module.Sequences;
import tlc2.tool.Action;
import tlc2.tool.BuiltInOPs;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.ToolGlobals;
import tlc2.util.Context;
import tlc2.value.IValue;
import tlc2.value.impl.BoolValue;
import tlc2.value.impl.FcnRcdValue;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.MethodValue;
import tlc2.value.impl.ModelValue;
import tlc2.value.impl.RecordValue;
import tlc2.value.impl.SetEnumValue;
import tlc2.value.impl.StringValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import util.UniqueString;

/** Host checks for decoded symmetric states; caches only proved pure projections. */
final class GpuCheckedInvariantChecker {
    static final String CACHE_ENTRIES_PROPERTY = "tlc.gpu.checked.invariant.cache.entries";
    private static final int MAX_KEY_VALUES = 65536;
    private static final int MAX_KEY_DEPTH = 64;
    private final ITool tool;
    private final Action[] invariants;
    private final ProjectionCache[] caches;
    private boolean[] hostOrdinals;
    private long fullStateDecodes;
    private long projectionDecodes;

    static GpuCheckedInvariantChecker hostOnly(final ITool tool, final int[] ordinals) {
        final GpuCheckedInvariantChecker checker =
                new GpuCheckedInvariantChecker(tool, new int[0]);
        checker.hostOrdinals = new boolean[tool.getInvariants().length];
        for (int ordinal : ordinals) {
            if (ordinal < 0 || ordinal >= checker.hostOrdinals.length
                    || checker.hostOrdinals[ordinal]) {
                throw new IllegalArgumentException("invalid or duplicate host invariant ordinal " + ordinal);
            }
            checker.hostOrdinals[ordinal] = true;
        }
        return checker;
    }

    GpuCheckedInvariantChecker(final ITool tool, final int[] deviceOrdinals) {
        this(tool, deviceOrdinals, Math.max(0,
                Integer.getInteger(CACHE_ENTRIES_PROPERTY, 8192)));
    }

    GpuCheckedInvariantChecker(final ITool tool, final int[] deviceOrdinals,
            final int capacity) {
        this.tool = tool;
        invariants = tool.getInvariants();
        caches = new ProjectionCache[invariants.length];
        if (capacity <= 0) return;
        final Set<Integer> compiled = new HashSet<Integer>();
        for (int ordinal : deviceOrdinals) compiled.add(ordinal);
        for (int ordinal = 0; ordinal < invariants.length; ordinal++) {
            if (compiled.contains(ordinal)) continue;
            final UniqueString[] dependencies;
            try {
                dependencies = dependencies(tool, invariants[ordinal]);
            } catch (RuntimeException unknownBinding) {
                continue;
            }
            if (dependencies != null) caches[ordinal] = new ProjectionCache(dependencies, capacity);
        }
    }

    void check(final TLCState state) {
        for (int ordinal = 0; ordinal < invariants.length; ordinal++) {
            if (hostOrdinals != null && !hostOrdinals[ordinal]) continue;
            final ProjectionCache cache = caches[ordinal];
            final ProjectionKey key = cache == null ? null : cache.key(state);
            if (cache != null && cache.contains(key)) continue;
            if (!tool.isValid(invariants[ordinal], state)) {
                throw new GpuTlaCheckedFrontier.InvariantViolationException(state, ordinal);
            }
            if (cache != null && key != null) cache.remember(key);
        }
    }

    void checkEncoded(final CheckedValueEncoder.EncodedSemanticState template,
            final long[] heap, final int[] roots, final int offset, final int level) {
        TLCState full = null;
        for (int ordinal = 0; ordinal < invariants.length; ordinal++) {
            if (hostOrdinals != null && !hostOrdinals[ordinal]) continue;
            final ProjectionCache cache = caches[ordinal];
            ProjectionKey key = null;
            if (cache != null) {
                final TLCState projection;
                if (full == null) {
                    projection = CheckedValueEncoder.decodeSemanticProjection(
                            template, heap, roots, offset, cache.dependencies);
                    projectionDecodes++;
                } else {
                    projection = full;
                }
                key = cache.key(projection);
                if (cache.contains(key)) continue;
            }
            if (full == null) {
                full = CheckedValueEncoder.decodeSemanticState(template, heap, roots, offset, level);
                fullStateDecodes++;
            }
            if (!tool.isValid(invariants[ordinal], full)) {
                throw new GpuTlaCheckedFrontier.InvariantViolationException(full, ordinal);
            }
            if (cache != null && key != null) cache.remember(key);
        }
    }

    long fullStateDecodes() { return fullStateDecodes; }

    void report(final boolean finished) {
        if (!Boolean.getBoolean(GpuCheckedExecutionPlan.REPORT_PROPERTY)) return;
        if (finished && hostOrdinals != null) {
            System.out.println("GPU checked invariant decoding: fullStates=" + fullStateDecodes
                    + ", projections=" + projectionDecodes);
        }
        for (int ordinal = 0; ordinal < caches.length; ordinal++) {
            if (hostOrdinals != null && !hostOrdinals[ordinal]) continue;
            final ProjectionCache cache = caches[ordinal];
            if (cache == null) continue;
            System.out.println("GPU checked invariant cache: invariant=" + invariants[ordinal].getName()
                    + ", dependencies=" + Arrays.toString(cache.dependencies)
                    + ", capacity=" + cache.capacity
                    + (finished ? ", hits=" + cache.hits + ", misses=" + cache.misses
                            + ", entries=" + cache.entries.size() : ""));
        }
    }

    String[] dependencyNames(final int ordinal) {
        if (caches[ordinal] == null) return new String[0];
        return Arrays.stream(caches[ordinal].dependencies).map(UniqueString::toString).toArray(String[]::new);
    }

    long hits(final int ordinal) { return caches[ordinal] == null ? 0L : caches[ordinal].hits; }
    long misses(final int ordinal) { return caches[ordinal] == null ? 0L : caches[ordinal].misses; }
    int size(final int ordinal) { return caches[ordinal] == null ? 0 : caches[ordinal].entries.size(); }

    private static UniqueString[] dependencies(final ITool tool, final Action invariant) {
        if (invariant.con != Context.Empty || !(invariant.pred instanceof LevelNode)) return null;
        final LevelNode predicate = (LevelNode) invariant.pred;
        if (predicate.getLevel() != 1) return null;
        final Set<UniqueString> variableNames = new HashSet<UniqueString>();
        for (OpDeclNode variable : TLCState.Empty.getVars()) variableNames.add(variable.getName());
        final Set<UniqueString> used = new HashSet<UniqueString>();
        for (SymbolNode symbol : predicate.getAllParams()) {
            if (symbol.getKind() == ASTConstants.VariableDeclKind
                    && variableNames.contains(symbol.getName())) {
                used.add(symbol.getName());
            } else if (symbol.getKind() != ASTConstants.ConstantDeclKind
                    || !concrete(tool.lookup(symbol, Context.Empty, false), new int[] { MAX_KEY_VALUES })) {
                return null;
            }
        }
        if (used.isEmpty() || used.size() == variableNames.size()) return null;

        // walkGraph follows recursive definitions, operator arguments and INSTANCE
        // substitutions. Parameter sets alone cannot detect impure Java overrides.
        final boolean[] pure = { true };
        predicate.walkGraph(new Hashtable<Integer, ExploreNode>(), new ExplorerVisitor<Void>() {
            private final Set<SymbolNode> inspected = new HashSet<SymbolNode>();

            @Override
            public void preVisit(final ExploreNode node) {
                final SymbolNode symbol;
                if (node instanceof OpApplNode) symbol = ((OpApplNode) node).getOperator();
                else if (node instanceof OpArgNode) symbol = ((OpArgNode) node).getOp();
                else return;
                if (!pure[0] || !inspected.add(symbol)) return;
                final int opcode = BuiltInOPs.getOpCode(symbol.getName());
                if (opcode != 0) {
                    pure[0] = !BuiltInOPs.isAction(opcode) && !BuiltInOPs.isTemporal(opcode)
                            && opcode != ToolGlobals.OPCODE_enabled;
                    return;
                }
                final Object resolved = tool.lookup(symbol, Context.Empty, false);
                if (resolved instanceof MethodValue) {
                    final Class<?> owner = ((MethodValue) resolved).getMethod().getDeclaringClass();
                    pure[0] = owner == Integers.class || owner == Naturals.class
                            || owner == Sequences.class || owner == FiniteSets.class;
                } else if (resolved instanceof IValue) {
                    pure[0] = concrete(resolved, new int[] { MAX_KEY_VALUES });
                } else if (resolved != symbol) {
                    // Config operator substitutions can introduce dependencies not
                    // present in SANY's original parameter set.
                    pure[0] = false;
                } else if (symbol.getKind() == ASTConstants.VariableDeclKind) {
                    pure[0] = used.contains(symbol.getName());
                } else {
                    pure[0] = symbol.getKind() == ASTConstants.UserDefinedOpKind
                            || symbol.getKind() == ASTConstants.FormalParamKind
                            || symbol.getKind() == ASTConstants.BoundSymbolKind;
                }
            }
        });
        if (!pure[0]) return null;
        final List<UniqueString> ordered = new ArrayList<UniqueString>();
        for (OpDeclNode variable : TLCState.Empty.getVars()) {
            if (used.contains(variable.getName())) ordered.add(variable.getName());
        }
        return ordered.toArray(new UniqueString[ordered.size()]);
    }

    private static boolean concrete(final Object object, final int[] budget) {
        return concrete(object, budget, 0);
    }

    private static boolean concrete(final Object object, final int[] budget, final int depth) {
        if (object == null || depth > MAX_KEY_DEPTH || --budget[0] < 0) return false;
        final Class<?> kind = object.getClass();
        if (kind == IntValue.class || kind == BoolValue.class
                || kind == StringValue.class || kind == ModelValue.class) return true;
        if (kind == TupleValue.class) return concreteValues(((TupleValue) object).elems, budget, depth + 1);
        if (kind == RecordValue.class) return concreteValues(((RecordValue) object).values, budget, depth + 1);
        if (kind == FcnRcdValue.class) {
            final FcnRcdValue function = (FcnRcdValue) object;
            return (function.domain == null || concreteValues(function.domain, budget, depth + 1))
                    && concreteValues(function.values, budget, depth + 1);
        }
        if (kind == SetEnumValue.class) {
            final SetEnumValue set = (SetEnumValue) object;
            for (int i = 0; i < set.elems.size(); i++) {
                if (!concrete(set.elems.elementAt(i), budget, depth + 1)) return false;
            }
            return true;
        }
        return false;
    }

    private static boolean concreteValues(final Value[] values, final int[] budget, final int depth) {
        for (Value value : values) if (!concrete(value, budget, depth)) return false;
        return true;
    }

    private static Value snapshot(final Value value) {
        if (value instanceof TupleValue) return new TupleValue(snapshotValues(((TupleValue) value).elems));
        if (value instanceof RecordValue) {
            final RecordValue record = (RecordValue) value;
            return new RecordValue(record.names.clone(), snapshotValues(record.values), false);
        }
        if (value instanceof FcnRcdValue) {
            final FcnRcdValue function = (FcnRcdValue) value;
            return function.domain == null
                    ? new FcnRcdValue(function.intv, snapshotValues(function.values))
                    : new FcnRcdValue(snapshotValues(function.domain), snapshotValues(function.values), false);
        }
        if (value instanceof SetEnumValue) {
            final SetEnumValue set = (SetEnumValue) value;
            final Value[] elements = new Value[set.elems.size()];
            for (int i = 0; i < elements.length; i++) elements[i] = snapshot(set.elems.elementAt(i));
            return new SetEnumValue(elements, false);
        }
        return value;
    }

    private static Value[] snapshotValues(final Value[] values) {
        final Value[] copy = new Value[values.length];
        for (int i = 0; i < values.length; i++) copy[i] = snapshot(values[i]);
        return copy;
    }

    private static final class ProjectionKey {
        private final Value[] values;
        private final int hash;

        private ProjectionKey(final Value[] values) {
            this.values = values;
            hash = Arrays.hashCode(values);
        }

        @Override public int hashCode() { return hash; }

        @Override public boolean equals(final Object other) {
            if (other == this) return true;
            if (!(other instanceof ProjectionKey)) return false;
            try {
                return Arrays.equals(values, ((ProjectionKey) other).values);
            } catch (RuntimeException incomparable) {
                return false;
            }
        }
    }

    private static final class ProjectionCache {
        private final UniqueString[] dependencies;
        private final int capacity;
        private final Map<ProjectionKey, Boolean> entries;
        private long hits;
        private long misses;

        private ProjectionCache(final UniqueString[] dependencies, final int capacity) {
            this.dependencies = dependencies;
            this.capacity = capacity;
            entries = new LinkedHashMap<ProjectionKey, Boolean>(16, 0.75f, true) {
                private static final long serialVersionUID = 1L;
                @Override protected boolean removeEldestEntry(final Map.Entry<ProjectionKey, Boolean> eldest) {
                    return size() > ProjectionCache.this.capacity;
                }
            };
        }

        private ProjectionKey key(final TLCState state) {
            final Value[] values = new Value[dependencies.length];
            final int[] budget = { MAX_KEY_VALUES };
            for (int i = 0; i < values.length; i++) {
                final IValue value = state.lookup(dependencies[i]);
                if (!concrete(value, budget)) return null;
                values[i] = (Value) value;
            }
            try {
                return new ProjectionKey(values);
            } catch (RuntimeException unhashable) {
                return null;
            }
        }

        private boolean contains(final ProjectionKey key) {
            // A fingerprint selects a bucket; full value equality proves a hit.
            if (key != null && entries.get(key) != null) {
                hits++;
                return true;
            }
            misses++;
            return false;
        }

        private void remember(final ProjectionKey key) {
            try {
                final Value[] values = snapshotValues(key.values);
                for (Value value : values) value.deepNormalize();
                entries.put(new ProjectionKey(values), Boolean.TRUE);
            } catch (RuntimeException uncacheable) {
                // Cache representation must never add an evaluation failure.
            }
        }
    }
}
