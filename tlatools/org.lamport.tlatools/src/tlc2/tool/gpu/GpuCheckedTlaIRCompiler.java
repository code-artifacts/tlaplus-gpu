package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Collections;
import java.util.Set;
import java.util.List;
import java.util.Map;

import tla2sany.semantic.ASTConstants;
import tla2sany.semantic.APSubstInNode;
import tla2sany.semantic.AtNode;
import tla2sany.semantic.ExprNode;
import tla2sany.semantic.LetInNode;
import tla2sany.semantic.ExprOrOpArgNode;
import tla2sany.semantic.FormalParamNode;
import tla2sany.semantic.OpApplNode;
import tla2sany.semantic.OpArgNode;
import tla2sany.semantic.OpDeclNode;
import tla2sany.semantic.OpDefNode;
import tla2sany.semantic.SemanticNode;
import tla2sany.semantic.SymbolNode;
import tla2sany.semantic.Subst;
import tla2sany.semantic.SubstInNode;
import tlc2.tool.Action;
import tlc2.tool.BuiltInOPs;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.ToolGlobals;
import tlc2.util.Context;
import tlc2.value.IValue;
import tlc2.value.impl.BoolValue;
import tlc2.value.impl.Enumerable;
import tlc2.value.impl.IntValue;
import tlc2.value.impl.LazyValue;
import tlc2.value.impl.MethodValue;
import tlc2.value.impl.OpValue;
import tlc2.value.impl.SetOfRcdsValue;
import tlc2.value.impl.StringValue;
import tlc2.value.impl.Value;
import tlc2.value.impl.ValueEnumeration;
import util.UniqueString;

public final class GpuCheckedTlaIRCompiler implements ToolGlobals {
    private static final ThreadLocal<Boolean> SEMANTIC_EXTENSIONS =
            new ThreadLocal<Boolean>();
    private final ITool tool;
    private final Context context;
    private final OpDeclNode[] vars;
    private final String[] varNames;
    private final Map<UniqueString, Integer> varIndex = new HashMap<UniqueString, Integer>();
    private final GpuCheckedTlaIR.Builder builder;
    private final GpuCheckedTlaIR.LocalSlots locals;
    private final Map<SymbolNode, OpDefNode> localOps;
    private final boolean nextStateReads;

    private GpuCheckedTlaIRCompiler(final ITool tool, final Context context, final OpDeclNode[] vars) {
        this(tool, context, vars, null, new GpuCheckedTlaIR.LocalSlots(), new HashMap<SymbolNode, OpDefNode>(), false);
    }

    private GpuCheckedTlaIRCompiler(final ITool tool, final Context context, final OpDeclNode[] vars,
            final GpuCheckedTlaIR.Builder builder, final GpuCheckedTlaIR.LocalSlots locals,
            final Map<SymbolNode, OpDefNode> localOps) {
        this(tool, context, vars, builder, locals, localOps, false);
    }

    private GpuCheckedTlaIRCompiler(final ITool tool, final Context context, final OpDeclNode[] vars,
            final GpuCheckedTlaIR.Builder builder, final GpuCheckedTlaIR.LocalSlots locals,
            final Map<SymbolNode, OpDefNode> localOps, final boolean nextStateReads) {
        this.tool = tool;
        this.context = context;
        this.vars = vars;
        this.varNames = new String[vars.length];
        for (int i = 0; i < vars.length; i++) {
            final UniqueString name = vars[i].getName();
            varNames[i] = name.toString();
            varIndex.put(name, Integer.valueOf(i));
        }
        this.locals = locals;
        this.localOps = localOps;
        this.nextStateReads = nextStateReads;
        this.builder = builder != null ? builder : new GpuCheckedTlaIR.Builder(varNames, locals);
    }

    public static GpuCheckedTlaIR compileAction(final ITool tool, final TLCState prototype, final Action action) {
        return compile(tool, action.con, prototype.getVars(), action.pred);
    }

    static GpuCheckedTlaIR compileLivenessAction(final ITool tool,
            final OpDeclNode[] vars, final Context context,
            final SemanticNode body, final SemanticNode subscript,
            final boolean boxAction) {
        return compileLivenessAction(tool, vars, context, body, subscript,
                boxAction, false);
    }

    static GpuCheckedTlaIR compileLivenessAction(final ITool tool,
            final OpDeclNode[] vars, final Context context,
            final SemanticNode body, final SemanticNode subscript,
            final boolean boxAction, final boolean negate) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(
                tool, context, vars);
        compiler.compileExpr(body);
        if (subscript != null) {
            compiler.compileUnchanged(subscript);
            if (boxAction) {
                compiler.builder.emit(GpuCheckedTlaIR.OP_OR);
            } else {
                compiler.builder.emit(GpuCheckedTlaIR.OP_NOT);
                compiler.builder.emit(GpuCheckedTlaIR.OP_AND);
            }
        }
        if (negate) compiler.builder.emit(GpuCheckedTlaIR.OP_NOT);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return compiler.builder.build();
    }

    public static GpuCheckedTlaIR compile(final ITool tool, final Context context, final OpDeclNode[] vars,
            final SemanticNode expr) {
        return compile(tool, context, vars, expr, new GpuCheckedTlaIR.LocalSlots());
    }

    static GpuCheckedTlaIR compileOrderedInvariant(final ITool tool, final Context context,
            final OpDeclNode[] vars, final SemanticNode expr, final List<Action> earlier,
            final int ordinal) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(tool, context, vars);
        compiler.builder.foldPredicateConstants = true;
        if (semanticExtensionsEnabled() && GpuCheckedInvariantReuse.enabled()) {
            compiler.builder.memoLabel = Integer.toString(ordinal);
        }
        // Only replace the leading, parameterless conjunct in the same lexical
        // context. The ordered invariant loop stops on the first false or error.
        SemanticNode first = null;
        ExprOrOpArgNode[] args = null;
        if (expr instanceof OpApplNode) {
            final OpApplNode node = (OpApplNode) expr;
            final int op = BuiltInOPs.getOpCode(node.getOperator().getName());
            if (op == OPCODE_cl || op == OPCODE_land) args = node.getArgs();
        }
        if (args != null && args.length > 1 && args[0] instanceof OpApplNode) {
            final OpApplNode call = (OpApplNode) args[0];
            if (call.getArgs().length == 0 && call.getOperator() instanceof OpDefNode
                    && tool.lookup(call.getOperator(), context, false) instanceof OpDefNode) {
                first = ((OpDefNode) tool.lookup(call.getOperator(), context, false)).getBody();
            }
        }
        boolean known = false;
        for (final Action previous : earlier) {
            if (previous.con == context && previous.pred == first) known = true;
        }
        if (known) compiler.compileShortCircuit(java.util.Arrays.copyOfRange(args, 1, args.length), true);
        else compiler.compileExpr(expr);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        final GpuCheckedTlaIR invariant = compiler.builder.build();
        final long[] program = invariant.program();
        // A standalone function membership check has no consumer of its
        // temporary local. Keep the tested function on the operand stack.
        if (semanticExtensionsEnabled() && program.length == 14
                && program[2] == GpuCheckedTlaIR.OP_SAVE_LOCAL
                && program[4] == GpuCheckedTlaIR.OP_LOAD_LOCAL
                && program[3] == program[5]) {
            final long[] direct = new long[10];
            System.arraycopy(program, 0, direct, 0, 2);
            System.arraycopy(program, 6, direct, 2, 8);
            if (GpuCheckedTlaIR.incrementalFunctionInvariant(direct, 0, direct.length)) {
                return new GpuCheckedTlaIR(direct, invariant.constantHeap(), invariant.variableNames());
            }
        }
        return invariant;
    }

    static GpuCheckedTlaIR compileStatePredicate(final ITool tool,
            final Context context, final OpDeclNode[] vars,
            final SemanticNode expr, final boolean negate) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(
                tool, context, vars);
        compiler.compileExpr(expr);
        if (negate) compiler.builder.emit(GpuCheckedTlaIR.OP_NOT);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return compiler.builder.build();
    }

    static GpuCheckedTlaIR compileBooleanConstant(final String[] variableNames,
            final boolean value) {
        final GpuCheckedTlaIR.Builder builder =
                new GpuCheckedTlaIR.Builder(variableNames);
        final int constant = builder.addConstant(value
                ? BoolValue.ValTrue : BoolValue.ValFalse);
        builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, constant);
        builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return builder.build();
    }

    static GpuCheckedTlaIR compile(final ITool tool, final Context context, final OpDeclNode[] vars,
            final SemanticNode expr, final GpuCheckedTlaIR.LocalSlots locals) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(tool, context, vars, null, locals,
                new HashMap<SymbolNode, OpDefNode>());
        compiler.compileExpr(expr);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return compiler.builder.build();
    }

    static GpuCheckedTlaIR compileUnchanged(final ITool tool, final Context context, final OpDeclNode[] vars,
            final SemanticNode expr, final GpuCheckedTlaIR.LocalSlots locals, final boolean negate) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(tool, context, vars, null, locals,
                new HashMap<SymbolNode, OpDefNode>());
        compiler.compileUnchanged(expr);
        if (negate) compiler.builder.emit(GpuCheckedTlaIR.OP_NOT);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return compiler.builder.build();
    }

    static GpuCheckedTlaIR compilePredicate(final ITool tool, final Context context, final OpDeclNode[] vars,
            final SemanticNode expr, final GpuCheckedTlaIR.LocalSlots locals, final boolean negate) {
        final GpuCheckedTlaIRCompiler compiler = new GpuCheckedTlaIRCompiler(tool, context, vars, null, locals,
                new HashMap<SymbolNode, OpDefNode>());
        compiler.compileExpr(expr);
        if (negate) compiler.builder.emit(GpuCheckedTlaIR.OP_NOT);
        compiler.builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return compiler.builder.build();
    }

    static GpuCheckedTlaIR compileTupleBinding(final OpDeclNode[] vars, final GpuCheckedTlaIR.LocalSlots locals,
            final Object tupleKey, final FormalParamNode[] formals) {
        final String[] names = new String[vars.length];
        for (int i = 0; i < vars.length; i++) names[i] = vars[i].getName().toString();
        final GpuCheckedTlaIR.Builder builder = new GpuCheckedTlaIR.Builder(names, locals);
        final int tupleSlot = locals.slot(tupleKey);
        for (int i = 0; i < formals.length; i++) {
            builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, tupleSlot);
            builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, builder.addConstant(IntValue.gen(i + 1)));
            builder.emit(GpuCheckedTlaIR.OP_FCN_APPLY);
            builder.emit(GpuCheckedTlaIR.OP_SAVE_LOCAL, locals.slot(formals[i]));
        }
        builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, builder.addConstant(BoolValue.ValTrue));
        builder.emit(GpuCheckedTlaIR.OP_RETURN);
        return builder.build();
    }

    static boolean isDirectOperator(final SymbolNode op) {
        final String name = op.getName().toString();
        return "/=".equals(name)
                || "\\notin".equals(name)
                || "\\subseteq".equals(name)
                || "=>".equals(name)
                || "\\equiv".equals(name)
                || "\\lnot".equals(name)
                || "~".equals(name)
                || "+".equals(name)
                || "-".equals(name)
                || "*".equals(name)
                || "<".equals(name)
                || "\\leq".equals(name)
                || "<=".equals(name)
                || ">".equals(name)
                || "\\geq".equals(name)
                || ">=".equals(name)
                || "..".equals(name)
                || "\\div".equals(name)
                || "%".equals(name)
                || "DOMAIN".equals(name)
                || "UNION".equals(name)
                || "SUBSET".equals(name)
                || "Cardinality".equals(name)
                || "Len".equals(name)
                || "Concat".equals(name)
                || "SelectSeq".equals(name)
                || "\\o".equals(name);
    }

    /**
     * A module instance substitution is a lexical binding, not a constant
     * expression.  Keeping the RHS as an AST plus its original context is
     * important: TLC evaluates a substitution RHS in the context outside the
     * substitution node, and the RHS can depend on the current state.
     */
    static final class GpuSubstitution {
        final SemanticNode expression;
        final Context context;

        private GpuSubstitution(final SemanticNode expression, final Context context) {
            this.expression = expression;
            this.context = context;
        }
    }

    static Context withSubstitutions(final Context context, final Subst[] substitutions) {
        Context result = context;
        for (Subst substitution : substitutions) {
            result = result.cons(substitution.getOp(),
                    new GpuSubstitution(substitution.getExpr(), context));
        }
        return result;
    }

    /** Translate compiler-only lexical thunks at a compile-time TLC eval boundary. */
    static Context evaluationContext(final Context context) {
        if (context == Context.Empty) return context;
        final Context tail = evaluationContext(context.next());
        final Object original = context.getValue();
        final Object value;
        if (original instanceof GpuSubstitution) {
            final GpuSubstitution substitution = (GpuSubstitution) original;
            value = new LazyValue(substitution.expression,
                    evaluationContext(substitution.context), false,
                    tlc2.tool.coverage.CostModel.DO_NOT_RECORD);
        } else value = original;
        if (tail == context.next() && value == original) return context;
        return context.getName() == null ? Context.branch(tail)
                : tail.cons(context.getName(), value);
    }

    private void compileExpr(final SemanticNode expr) {
        if (expr == null) {
            throw unsupported("null expression");
        }
        if (expr.getKind() == ASTConstants.OpApplKind) {
            final int start = builder.currentOffset();
            compileOpAppl((OpApplNode) expr);
            if (builder.foldPredicateConstants) builder.foldLiteralConstructor(start);
            builder.memoRegion(start);
            return;
        }
        if (expr.getKind() == ASTConstants.LetInKind) {
            compileLet((LetInNode) expr);
            return;
        }
        if (expr.getKind() == ASTConstants.AtNodeKind) {
            compileAt((AtNode) expr);
            return;
        }
        if (expr.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) expr;
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool,
                    withSubstitutions(context, substitution.getSubsts()), vars, builder, locals,
                    localOps, nextStateReads);
            nested.compileExpr(substitution.getBody());
            return;
        }
        if (expr.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) expr;
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool,
                    withSubstitutions(context, substitution.getSubsts()), vars, builder, locals,
                    localOps, nextStateReads);
            nested.compileExpr(substitution.getBody());
            return;
        }
        if (expr instanceof SymbolNode) {
            compileSymbolReference((SymbolNode) expr);
            return;
        }
        compileConstant(expr);
    }

    private static final class RuntimeArgument {
        final int slot;
        RuntimeArgument(final int slot) { this.slot = slot; }
    }

    private static final class RecursiveFunction {
        final OpDefNode definition;
        final boolean primed;
        final Map<SymbolNode, Object> captures;
        final List<Integer> callers = new ArrayList<Integer>();
        int entry = -1;
        RecursiveFunction(OpDefNode definition, boolean primed, Map<SymbolNode, Object> captures) {
            this.definition = definition; this.primed = primed; this.captures = captures;
        }
    }

    // Functions and argument thunks are emitted once, after the expression's RETURN.
    // An already registered function is reused before its body is compiled.
    @SuppressWarnings("unchecked")
    private void compileRecursiveCall(final OpDefNode definition, final ExprOrOpArgNode[] args) {
        if (definition.getParams().length != args.length) throw unsupported("recursive call arity mismatch");
        for (FormalParamNode formal : definition.getParams()) {
            if (formal.getArity() != 0) throw unsupported("recursive higher-order parameters require closures");
        }
        if (builder.calls == null) builder.calls = new ArrayList<RecursiveFunction>();
        final List<RecursiveFunction> functions = (List<RecursiveFunction>) builder.calls;
        final Map<SymbolNode, Object> captures = recursiveCaptures(definition);
        RecursiveFunction found = null;
        for (RecursiveFunction f : functions) {
            if (f.definition == definition && f.primed == nextStateReads && sameCaptures(f.captures, captures)) {
                found = f; break;
            }
        }
        if (found == null) {
            final RecursiveFunction function = new RecursiveFunction(definition, nextStateReads, captures);
            functions.add(function);
            final Context lexical = context;
            final Map<SymbolNode, OpDefNode> lexicalOps = new HashMap<SymbolNode, OpDefNode>(localOps);
            builder.subprograms.add(new Runnable() { public void run() {
                function.entry = builder.currentOffset();
                for (Integer call : function.callers) builder.patchOperand(call,
                        ((long) args.length << 32) | (long) function.entry);
                builder.emit(GpuCheckedTlaIR.OP_FUNCTION,
                        ((long) GpuCheckedTlaIR.CALL_ABI_VERSION << 32) | args.length
                        | (strictSingleFormal(definition) ? 0x10000L : 0L));
                Context bindings = lexical;
                for (int i = definition.getParams().length - 1; i >= 0; i--) {
                    final FormalParamNode formal = definition.getParams()[i];
                    final int slot = locals.slot(formal);
                    bindings = bindings.cons(formal, new RuntimeArgument(slot));
                    builder.emit(GpuCheckedTlaIR.OP_BIND_ARGUMENT, slot);
                }
                new GpuCheckedTlaIRCompiler(tool, bindings, vars, builder, locals, lexicalOps,
                        function.primed).compileExpr(definition.getBody());
                builder.emit(GpuCheckedTlaIR.OP_SUBRETURN);
            }});
            found = function;
        }
        for (final ExprOrOpArgNode argument : args) {
            if (!(argument instanceof ExprNode)) throw unsupported("recursive operator-valued actual parameter");
            final int thunk = builder.emitJump(GpuCheckedTlaIR.OP_THUNK);
            builder.subprograms.add(new Runnable() { public void run() {
                builder.patchOperand(thunk, builder.currentOffset());
                compileExpr(argument);
                builder.emit(GpuCheckedTlaIR.OP_SUBRETURN);
            }});
        }
        final int call = builder.emitJump(GpuCheckedTlaIR.OP_CALL);
        if (found.entry >= 0) builder.patchOperand(call, ((long) args.length << 32) | found.entry);
        else found.callers.add(Integer.valueOf(call));
    }

    private Map<SymbolNode, Object> recursiveCaptures(final OpDefNode definition) {
        final GpuCheckedRecursiveAnalysis.Summary summary = new GpuCheckedRecursiveAnalysis().of(definition);
        final Set<SymbolNode> symbols = Collections.newSetFromMap(new IdentityHashMap<SymbolNode, Boolean>());
        symbols.addAll(summary.reads); symbols.addAll(summary.primed);
        for (FormalParamNode parameter : definition.getParams()) symbols.remove(parameter);
        final Map<SymbolNode, Object> result = new IdentityHashMap<SymbolNode, Object>();
        for (SymbolNode symbol : symbols) {
            final Object value = context.lookup(symbol);
            if (value != null) result.put(symbol, value);
        }
        return result;
    }

    /** Conservative strictness proof; unfamiliar control flow retains ordinary calls. */
    private static boolean strictSingleFormal(final OpDefNode definition) {
        if (definition.getParams().length != 1 || !(definition.getBody() instanceof OpApplNode)) return false;
        final OpApplNode body = (OpApplNode) definition.getBody();
        if (BuiltInOPs.getOpCode(body.getOperator().getName()) != OPCODE_ite) return false;
        return forcesFormal(body.getArgs()[0], definition.getParams()[0]);
    }

    private static boolean forcesFormal(final SemanticNode expression, final FormalParamNode formal) {
        if (!(expression instanceof OpApplNode)) return false;
        final OpApplNode appl = (OpApplNode) expression;
        if (appl.getOperator() == formal) return true;
        final String name = appl.getOperator().getName().toString();
        final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
        final boolean strict = opcode == OPCODE_eq || opcode == OPCODE_in
                || opcode == OPCODE_fa || opcode == OPCODE_lnot
                || "+".equals(name) || "-".equals(name) || "*".equals(name)
                || "<".equals(name) || "<=".equals(name) || ">".equals(name)
                || ">=".equals(name) || "\\leq".equals(name) || "\\geq".equals(name);
        if (!strict) return false;
        for (ExprOrOpArgNode arg : appl.getArgs()) if (forcesFormal(arg, formal)) return true;
        return false;
    }

    private static boolean sameCaptures(Map<SymbolNode, Object> a, Map<SymbolNode, Object> b) {
        if (a.size() != b.size()) return false;
        for (Map.Entry<SymbolNode, Object> entry : a.entrySet()) {
            final Object left = entry.getValue(), right = b.get(entry.getKey());
            if (left == right) continue;
            if (left instanceof RuntimeArgument && right instanceof RuntimeArgument
                    && ((RuntimeArgument) left).slot == ((RuntimeArgument) right).slot) continue;
            // Compiler substitutions retain the exact source expression and outer environment.
            if (left instanceof GpuSubstitution && right instanceof GpuSubstitution) {
                final GpuSubstitution x = (GpuSubstitution) left, y = (GpuSubstitution) right;
                if (x.expression == y.expression && x.context == y.context) continue;
            }
            return false;
        }
        return true;
    }

    private boolean compileContextBinding(final SymbolNode symbol) {
        final Object bound = context.lookup(symbol);
        if (bound instanceof RuntimeArgument) {
            builder.emit(GpuCheckedTlaIR.OP_FORCE_LOCAL, ((RuntimeArgument) bound).slot);
            return true;
        }
        if (bound instanceof GpuSubstitution) {
            final GpuSubstitution substitution = (GpuSubstitution) bound;
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, substitution.context, vars,
                    builder, locals, localOps, nextStateReads);
            nested.compileExpr(substitution.expression);
            return true;
        }
        if (bound instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) bound;
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, lazy.con, vars, builder, locals,
                    localOps, nextStateReads);
            nested.compileExpr(lazy.expr);
            return true;
        }
        if (bound instanceof IValue) {
            emitConstant((IValue) bound);
            return true;
        }
        if (locals.contains(symbol)) {
            builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, locals.slot(symbol));
            return true;
        }
        return false;
    }

    private void compileSymbolReference(final SymbolNode symbol) {
        if (compileContextBinding(symbol)) return;
        if (symbol.getKind() == ASTConstants.VariableDeclKind) {
            builder.emit(nextStateReads ? GpuCheckedTlaIR.OP_LOAD_NEXT_VAR : GpuCheckedTlaIR.OP_LOAD_VAR,
                    varIndex(symbol.getName()));
            return;
        }
        throw unsupported("unbound GPU expression symbol: " + symbol
                + " identity=" + System.identityHashCode(symbol)
                + " localSlots=" + locals.size());
    }

    private void compileOpAppl(final OpApplNode node) {
        final SymbolNode op = node.getOperator();
        final ExprOrOpArgNode[] args = node.getArgs();
        if ((op.getKind() == ASTConstants.ConstantDeclKind
                || op.getKind() == ASTConstants.VariableDeclKind
                || op.getKind() == ASTConstants.FormalParamKind
                || op.getKind() == ASTConstants.BoundSymbolKind)
                && context.lookup(op) != null) {
            if (args.length != 0) {
                throw unsupported("substituted value/operator application with arguments is not supported: " + node);
            }
            if (compileContextBinding(op)) return;
        }
        if (op.getKind() == ASTConstants.FormalParamKind
                || op.getKind() == ASTConstants.BoundSymbolKind) {
            final Object bound = context.lookup(op);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, lazy.con, vars, builder, locals,
                        localOps, nextStateReads);
                nested.compileExpr(lazy.expr);
            } else if (bound instanceof IValue) {
                emitConstant((IValue) bound);
            } else if (locals.contains(op)) {
                builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, locals.slot(op));
            } else {
                throw unsupported("unbound formal parameter: " + op + " identity=" + System.identityHashCode(op) + " localSlots=" + locals.size());
            }
            return;
        }
        if (op.getKind() == ASTConstants.VariableDeclKind) {
            builder.emit(nextStateReads ? GpuCheckedTlaIR.OP_LOAD_NEXT_VAR : GpuCheckedTlaIR.OP_LOAD_VAR,
                    varIndex(op.getName()));
            if (args.length == 0) {
                return;
            }
            if (args.length != 1) {
                throw unsupported("function application currently supports one argument: " + node);
            }
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_FCN_APPLY);
            return;
        }

        final int opcode = BuiltInOPs.getOpCode(op.getName());
        final String opName = op.getName().toString();
        if (semanticExtensionsEnabled()
                && op.getKind() == ASTConstants.UserDefinedOpKind
                && "SetToSeq".equals(opName)) {
            if (!GpuCheckedSemanticSpecializations.isSetToSeq(tool, op, context)) {
                throw unsupported("SetToSeq does not match the bounded GPU specialization");
            }
            requireArity(args, 1, "SetToSeq");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_SET_TO_SEQ);
            return;
        }
        if ("/=".equals(opName)) {
            requireArity(args, 2, "/=");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_NEQ);
            return;
        }
        if ("\\notin".equals(opName)) {
            requireArity(args, 2, "notin");
            compileMembership(args[0], args[1]);
            builder.emit(GpuCheckedTlaIR.OP_NOT);
            return;
        }
        if ("\\subseteq".equals(opName)) {
            requireArity(args, 2, "subseteq");
            compileSubset(args[0], args[1]);
            return;
        }
        if ("=>".equals(opName)) {
            requireArity(args, 2, "=>");
            compileImplies(args);
            return;
        }
        if ("\\equiv".equals(opName)) {
            requireArity(args, 2, "equiv");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_EQUIV);
            return;
        }
        if ("\\lnot".equals(opName) || "~".equals(opName)) {
            requireArity(args, 1, "~");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_NOT);
            return;
        }
        if ("+".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_ADD, "+");
            return;
        }
        if ("-".equals(opName)) {
            if (args.length == 1) {
                compileExpr(args[0]);
                builder.emit(GpuCheckedTlaIR.OP_NEG);
            } else {
                compileBinary(args, GpuCheckedTlaIR.OP_SUB, "-");
            }
            return;
        }
        if ("*".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_MUL, "*");
            return;
        }
        if ("\\div".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_DIV, "\\div");
            return;
        }
        if ("%".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_MOD, "%");
            return;
        }
        if ("<".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_LT, "<");
            return;
        }
        if ("\\leq".equals(opName) || "<=".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_LE, "<=");
            return;
        }
        if (">".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_GT, ">");
            return;
        }
        if ("\\geq".equals(opName) || ">=".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_GE, ">=");
            return;
        }
        if ("..".equals(opName)) {
            compileBinary(args, GpuCheckedTlaIR.OP_INTERVAL, "..");
            return;
        }
        if ("DOMAIN".equals(opName)) {
            requireArity(args, 1, "DOMAIN");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_DOMAIN);
            return;
        }
        if ("UNION".equals(opName)) {
            requireArity(args, 1, "UNION");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_UNION);
            return;
        }
        if ("SUBSET".equals(opName)) {
            requireArity(args, 1, "SUBSET");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_SUBSET);
            return;
        }
        // These operators are defined in the standard modules but replaced by
        // TLC Java implementations.  Inlining their TLA+ definitions would
        // introduce recursive CHOOSE/quantifier expressions that do not have
        // the same semantics as the TLC override (and can depend on runtime
        // state).  Lower them to the corresponding GPU value operations.
        if ("Cardinality".equals(opName)) {
            requireArity(args, 1, "Cardinality");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_CARDINALITY);
            return;
        }
        if ("Len".equals(opName)) {
            requireArity(args, 1, "Len");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_LEN);
            return;
        }
        if ("Concat".equals(opName) || "\\o".equals(opName)) {
            requireArity(args, 2, "\\o");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_CONCAT);
            return;
        }
        if ("SelectSeq".equals(opName)) {
            compileSelectSeq(args);
            return;
        }
        if (op.getKind() == ASTConstants.UserDefinedOpKind) {
            final Object resolved = tool.lookup(op, context, false);
            // TLC resolves unary minus (-.) through the standard Integers override.
            // OP_NEG preserves its integer type and overflow checks.
            if (resolved instanceof MethodValue
                    && ((MethodValue) resolved).getMethod().getDeclaringClass() == tlc2.module.Integers.class
                    && "Neg".equals(((MethodValue) resolved).getMethod().getName())) {
                requireArity(args, 1, "-.");
                compileExpr(args[0]);
                builder.emit(GpuCheckedTlaIR.OP_NEG);
                return;
            }
            final boolean sequenceDefinition = resolved instanceof MethodValue
                    && ((MethodValue) resolved).getMethod().getDeclaringClass() == tlc2.module.Sequences.class
                    && ((MethodValue) resolved).getMethod().getName().equals(opName)
                    && ("Head".equals(opName) || "Tail".equals(opName) || "Append".equals(opName));
            if (resolved instanceof OpValue && !sequenceDefinition) {
                throw unsupported("Java operator has no GPU implementation: " + opName);
            }
            if (resolved instanceof IValue && !(resolved instanceof OpValue)) {
                if (args.length != 0) {
                    throw unsupported("configured value is applied as an operator: " + node);
                }
                emitConstant((IValue) resolved);
                return;
            }
            if (resolved instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) resolved;
                final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, lazy.con, vars,
                        builder, locals, localOps, nextStateReads);
                nested.compileExpr(lazy.expr);
                return;
            }
            final OpDefNode opDef = resolved instanceof OpDefNode
                    ? (OpDefNode) resolved : (OpDefNode) op;
            if (opDef.getInRecursive()) {
                compileRecursiveCall(opDef, args);
                return;
            }
            final OpDefNode lexicalDef = localOps.get(op);
            final Context opContext = tool.getOpContext(opDef, args, context, true);
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, opContext, vars, builder, locals,
                    localOps, nextStateReads);
            nested.compileExpr(lexicalDef == null ? opDef.getBody() : lexicalDef.getBody());
            return;
        }
        switch (opcode) {
        case OPCODE_bc:
            compileBoundedChoose(node);
            return;
        case OPCODE_uc:
            compileUnboundedChoose(node);
            return;
        case OPCODE_cup:
            compileBinary(args, GpuCheckedTlaIR.OP_SET_UNION, "\\union");
            return;
        case OPCODE_cap:
            compileBinary(args, GpuCheckedTlaIR.OP_SET_INTERSECT, "\\intersect");
            return;
        case OPCODE_setdiff:
            compileBinary(args, GpuCheckedTlaIR.OP_SET_DIFF, "\\");
            return;
        case OPCODE_tup:
            compileTuple(args);
            return;
        case OPCODE_cp:
            compileCartesian(args);
            return;
        case OPCODE_fc:
        case OPCODE_nrfs:
            compileFunctionConstructor(node);
            return;
        case OPCODE_sso:
            compileDynamicCollection(node, false);
            return;
        case OPCODE_soa:
            compileDynamicCollection(node, true);
            return;
        case OPCODE_se:
            compileSetEnum(args);
            return;
        case OPCODE_sor:
            compileSetOfRecords(args);
            return;
        case OPCODE_sof:
            compileSetOfFunctions(args);
            return;
        case OPCODE_rc:
            compileRecordConstructor(args);
            return;
        case OPCODE_rs:
            compileRecordSelect(args);
            return;
        case OPCODE_exc:
            compileExcept(args);
            return;
        case OPCODE_prime:
            compilePrime(args);
            return;
        case OPCODE_eq:
            requireArity(args, 2, "=");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_EQ);
            return;
        case OPCODE_in:
            requireArity(args, 2, "\\in");
            compileMembership(args[0], args[1]);
            return;
        case OPCODE_fa:
            requireArity(args, 2, "function application");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_FCN_APPLY);
            return;
        case OPCODE_ite:
            compileIfThenElse(args);
            return;
        case OPCODE_case:
            compileCase(args);
            return;
        case OPCODE_land:
        case OPCODE_cl:
            compileShortCircuit(args, true);
            return;
        case OPCODE_lor:
        case OPCODE_dl:
            compileShortCircuit(args, false);
            return;
        case OPCODE_lnot:
            requireArity(args, 1, "~");
            compileExpr(args[0]);
            builder.emit(GpuCheckedTlaIR.OP_NOT);
            return;
        case OPCODE_implies:
            requireArity(args, 2, "=>");
            compileImplies(args);
            return;
        case OPCODE_equiv:
            requireArity(args, 2, "equiv");
            compileExpr(args[0]);
            compileExpr(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_EQUIV);
            return;
        case OPCODE_be:
            requireArity(args, 1, "BoundedExists");
            compileBoundedQuantifier(node, true);
            return;
        case OPCODE_bf:
            requireArity(args, 1, "BoundedForall");
            compileBoundedQuantifier(node, false);
            return;
        case OPCODE_unchanged:
            requireArity(args, 1, "UNCHANGED");
            compileUnchanged(args[0]);
            return;
        case OPCODE_sa:
            requireArity(args, 2, "[A]_v");
            compileExpr(args[0]);
            compileUnchanged(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_OR);
            return;
        case OPCODE_aa:
            requireArity(args, 2, "<<A>>_v");
            compileExpr(args[0]);
            compileUnchanged(args[1]);
            builder.emit(GpuCheckedTlaIR.OP_NOT);
            builder.emit(GpuCheckedTlaIR.OP_AND);
            return;
        default:
            compileConstant(node);
            return;
        }
    }

    static boolean pushSemanticExtensions(final boolean enabled) {
        final boolean previous = semanticExtensionsEnabled();
        SEMANTIC_EXTENSIONS.set(Boolean.valueOf(enabled));
        return previous;
    }

    static void restoreSemanticExtensions(final boolean previous) {
        if (previous) SEMANTIC_EXTENSIONS.set(Boolean.TRUE);
        else SEMANTIC_EXTENSIONS.remove();
    }

    private static boolean semanticExtensionsEnabled() {
        return Boolean.TRUE.equals(SEMANTIC_EXTENSIONS.get());
    }

    private void compileIfThenElse(final ExprOrOpArgNode[] args) {
        requireArity(args, 3, "IF THEN ELSE");
        compileExpr(args[0]);
        final int jumpToElse = builder.emitJump(GpuCheckedTlaIR.OP_JUMP_IF_FALSE);
        compileExpr(args[1]);
        final int jumpToEnd = builder.emitJump(GpuCheckedTlaIR.OP_JUMP);
        final int elseOffset = builder.currentOffset();
        builder.patchOperand(jumpToElse, elseOffset);
        compileExpr(args[2]);
        builder.patchOperand(jumpToEnd, builder.currentOffset());
    }

    private void compileImplies(final ExprOrOpArgNode[] args) {
        compileExpr(args[0]);
        final int jumpToTrue = builder.emitJump(GpuCheckedTlaIR.OP_JUMP_IF_FALSE);
        compileExpr(args[1]);
        final int jumpToEnd = builder.emitJump(GpuCheckedTlaIR.OP_JUMP);
        builder.patchOperand(jumpToTrue, builder.currentOffset());
        emitConstant(BoolValue.ValTrue);
        builder.patchOperand(jumpToEnd, builder.currentOffset());
    }

    private void compileCase(final ExprOrOpArgNode[] args) {
        if (args.length == 0) {
            throw unsupported("CASE without arms");
        }
        final List<Integer> jumpsToEnd = new ArrayList<Integer>();
        for (int i = 0; i < args.length; i++) {
            if (args[i].getKind() != ASTConstants.OpApplKind) {
                throw unsupported("CASE arm is not a pair: " + args[i]);
            }
            final OpApplNode pair = (OpApplNode) args[i];
            if (BuiltInOPs.getOpCode(pair.getOperator().getName()) != OPCODE_pair) {
                throw unsupported("CASE arm is not a pair: " + args[i]);
            }
            final ExprOrOpArgNode[] pairArgs = pair.getArgs();
            requireArity(pairArgs, 2, "CASE arm");
            if (pairArgs[0] == null) {
                if (i != args.length - 1) {
                    throw unsupported("CASE OTHER arm must be last");
                }
                compileExpr(pairArgs[1]);
                break;
            }
            compileExpr(pairArgs[0]);
            final int jumpToNextArm = builder.emitJump(GpuCheckedTlaIR.OP_JUMP_IF_FALSE);
            compileExpr(pairArgs[1]);
            jumpsToEnd.add(Integer.valueOf(builder.emitJump(GpuCheckedTlaIR.OP_JUMP)));
            builder.patchOperand(jumpToNextArm, builder.currentOffset());
        }
        final int endOffset = builder.currentOffset();
        for (Integer jump : jumpsToEnd) {
            builder.patchOperand(jump.intValue(), endOffset);
        }
    }

    private boolean containsRuntimeArgument(SemanticNode node, Set<SemanticNode> seen) {
        if (node == null || !seen.add(node)) return false;
        if (node instanceof OpApplNode) {
            OpApplNode appl = (OpApplNode) node;
            Object bound = context.lookup(appl.getOperator());
            if (bound instanceof RuntimeArgument) return true;
            if (bound instanceof LazyValue && containsRuntimeArgument(((LazyValue) bound).expr, seen)) return true;
            for (ExprOrOpArgNode arg : appl.getArgs()) if (containsRuntimeArgument(arg, seen)) return true;
        }
        return false;
    }

    private void compilePrime(final ExprOrOpArgNode[] args) {
        requireArity(args, 1, "prime");
        final Set<SemanticNode> seen = Collections.newSetFromMap(new IdentityHashMap<SemanticNode, Boolean>());
        if (containsRuntimeArgument(args[0], seen)) throw unsupported("prime over a recursive runtime formal is not supported");
        final GpuCheckedTlaIRCompiler next = new GpuCheckedTlaIRCompiler(tool, context, vars,
                builder, locals, localOps, true);
        next.compileExpr(args[0]);
    }

    private void compileUnchanged(final SemanticNode expr) {
        if (expr.getKind() == ASTConstants.LetInKind) {
            final LetInNode let = (LetInNode) expr;
            final Map<SymbolNode, OpDefNode> defs = new HashMap<SymbolNode, OpDefNode>(localOps);
            for (OpDefNode def : let.getLets()) defs.put(def, def);
            final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, context, vars, builder, locals, defs,
                    nextStateReads);
            nested.compileUnchanged(let.getBody());
            return;
        }
        if (expr.getKind() == ASTConstants.OpApplKind) {
            final OpApplNode appl = (OpApplNode) expr;
            final SymbolNode operator = appl.getOperator();
            if (operator.getKind() == ASTConstants.FormalParamKind) {
                final Object bound = context.lookup(operator);
                if (bound instanceof LazyValue) {
                    final LazyValue lazy = (LazyValue) bound;
                    final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, lazy.con, vars, builder, locals,
                            localOps, nextStateReads);
                    nested.compileUnchanged(lazy.expr);
                    return;
                }
            }
            if (operator.getKind() == ASTConstants.UserDefinedOpKind
                    && !isDirectOperator(operator)) {
                final OpDefNode opDef = (OpDefNode) operator;
                final OpDefNode lexicalDef = localOps.get(operator);
                final Context opContext = tool.getOpContext(opDef, appl.getArgs(), context, true);
                final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, opContext, vars, builder, locals,
                        localOps, nextStateReads);
                nested.compileUnchanged(lexicalDef == null ? opDef.getBody() : lexicalDef.getBody());
                return;
            }
            final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
            if (opcode == OPCODE_tup) {
                final ExprOrOpArgNode[] args = appl.getArgs();
                compileUnchangedList(args);
                return;
            }
            if (appl.getOperator().getKind() == ASTConstants.VariableDeclKind) {
                compileUnchangedVar(appl.getOperator().getName());
                return;
            }
        }
        compileExpr(expr);
        final GpuCheckedTlaIRCompiler next = new GpuCheckedTlaIRCompiler(tool, context, vars, builder, locals, localOps, true);
        next.compileExpr(expr);
        builder.emit(GpuCheckedTlaIR.OP_EQ);
    }

    private void compileUnchangedList(final ExprOrOpArgNode[] args) {
        if (args.length == 0) {
            emitConstant(BoolValue.ValTrue);
            return;
        }
        compileUnchanged(args[0]);
        for (int i = 1; i < args.length; i++) {
            compileUnchanged(args[i]);
            builder.emit(GpuCheckedTlaIR.OP_AND);
        }
    }

    private void compileUnchangedVar(final UniqueString name) {
        final int index = varIndex(name);
        builder.emit(GpuCheckedTlaIR.OP_LOAD_VAR, index);
        builder.emit(GpuCheckedTlaIR.OP_LOAD_NEXT_VAR, index);
        builder.emit(GpuCheckedTlaIR.OP_EQ);
    }

    private void compileBinary(final ExprOrOpArgNode[] args, final int op, final String name) {
        requireArity(args, 2, name);
        compileExpr(args[0]);
        compileExpr(args[1]);
        builder.emit(op);
    }

    private void compileMembership(final SemanticNode element, final SemanticNode set) {
        final SemanticNode base = invariantPowersetBase(set);
        if (base != null) {
            compileExpr(element);
            compileExpr(base);
            builder.emit(GpuCheckedTlaIR.OP_POWERSET_MEMBER);
            return;
        }
        if (!hasStructuredMembershipSet(set)) {
            compileExpr(element);
            compileExpr(set);
            builder.emit(GpuCheckedTlaIR.OP_MEMBER);
            return;
        }
        final int elementSlot = locals.slot(new Object());
        compileExpr(element);
        builder.emit(GpuCheckedTlaIR.OP_SAVE_LOCAL, elementSlot);
        compileMembershipAgainstLocal(elementSlot, set);
    }

    private void compileSubset(final SemanticNode left, final SemanticNode right) {
        compileExpr(left);
        final int elementSlot = locals.acquireTemporary();
        try {
            final int begin = builder.emitJump(GpuCheckedTlaIR.OP_FORALL_BEGIN);
            final int bodyStart = builder.currentOffset();
            compileMembershipAgainstLocal(elementSlot, right);
            final int next = builder.emitJump(GpuCheckedTlaIR.OP_FORALL_NEXT);
            builder.patchOperand(begin, packLoop(elementSlot, builder.currentOffset()));
            builder.patchOperand(next, bodyStart);
        } finally {
            locals.releaseTemporary();
        }
    }

    private SemanticNode invariantPowersetBase(final SemanticNode set) {
        if (!semanticExtensionsEnabled() || !builder.foldPredicateConstants
                || !(set instanceof OpApplNode)) return null;
        final OpApplNode application = (OpApplNode) set;
        return BuiltInOPs.getOpCode(application.getOperator().getName()) == OPCODE_subset
                && application.getArgs().length == 1 ? application.getArgs()[0] : null;
    }

    private boolean hasStructuredMembershipSet(final SemanticNode set) {
        if (set == null) return false;
        if (set.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode subst = (SubstInNode) set;
            return compilerWithSubstitutions(subst.getSubsts())
                    .hasStructuredMembershipSet(subst.getBody());
        }
        if (set.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode subst = (APSubstInNode) set;
            return compilerWithSubstitutions(subst.getSubsts())
                    .hasStructuredMembershipSet(subst.getBody());
        }
        if (set.getKind() == ASTConstants.LetInKind) {
            final LetInNode let = (LetInNode) set;
            return compilerWithLets(let).hasStructuredMembershipSet(let.getBody());
        }
        if (set.getKind() != ASTConstants.OpApplKind) return false;

        final OpApplNode appl = (OpApplNode) set;
        final SymbolNode op = appl.getOperator();
        if (op.getKind() == ASTConstants.UserDefinedOpKind && !isDirectOperator(op)) {
            final GpuCheckedTlaIRCompiler nested = compilerForUserOperator(appl);
            return nested != null && nested.hasStructuredMembershipSet(
                    userOperatorBody(appl));
        }
        final int opcode = BuiltInOPs.getOpCode(op.getName());
        if (opcode == OPCODE_sof || opcode == OPCODE_sor
                || invariantPowersetBase(set) != null) return true;
        if (opcode == OPCODE_cup) {
            for (ExprOrOpArgNode arg : appl.getArgs()) {
                if (hasStructuredMembershipSet(arg)) return true;
            }
        }
        return false;
    }

    private void compileMembershipAgainstLocal(final int elementSlot, final SemanticNode set) {
        final SemanticNode base = invariantPowersetBase(set);
        if (base != null) {
            builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, elementSlot);
            compileExpr(base);
            builder.emit(GpuCheckedTlaIR.OP_POWERSET_MEMBER);
            return;
        }
        if (set.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode subst = (SubstInNode) set;
            compilerWithSubstitutions(subst.getSubsts())
                    .compileMembershipAgainstLocal(elementSlot, subst.getBody());
            return;
        }
        if (set.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode subst = (APSubstInNode) set;
            compilerWithSubstitutions(subst.getSubsts())
                    .compileMembershipAgainstLocal(elementSlot, subst.getBody());
            return;
        }
        if (set.getKind() == ASTConstants.LetInKind) {
            final LetInNode let = (LetInNode) set;
            compilerWithLets(let).compileMembershipAgainstLocal(elementSlot, let.getBody());
            return;
        }
        if (set.getKind() == ASTConstants.OpApplKind) {
            final OpApplNode appl = (OpApplNode) set;
            final SymbolNode op = appl.getOperator();
            if (op.getKind() == ASTConstants.UserDefinedOpKind && !isDirectOperator(op)) {
                final GpuCheckedTlaIRCompiler nested = compilerForUserOperator(appl);
                if (nested != null) {
                    nested.compileMembershipAgainstLocal(elementSlot,
                            userOperatorBody(appl));
                    return;
                }
            }
            final int opcode = BuiltInOPs.getOpCode(op.getName());
            if (opcode == OPCODE_cup) {
                final ExprOrOpArgNode[] args = appl.getArgs();
                if (args.length == 0) {
                    emitConstant(BoolValue.ValFalse);
                    return;
                }
                compileMembershipAgainstLocal(elementSlot, args[0]);
                for (int i = 1; i < args.length; i++) {
                    compileMembershipAgainstLocal(elementSlot, args[i]);
                    builder.emit(GpuCheckedTlaIR.OP_OR);
                }
                return;
            }
            if (opcode == OPCODE_sof) {
                final ExprOrOpArgNode[] args = appl.getArgs();
                requireArity(args, 2, "set of functions");
                builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, elementSlot);
                compileExpr(args[0]);
                final SemanticNode rangeBase = invariantPowersetBase(args[1]);
                compileExpr(rangeBase != null ? rangeBase : args[1]);
                builder.emit(rangeBase != null ? GpuCheckedTlaIR.OP_FCN_POWERSET_MEMBER
                        : GpuCheckedTlaIR.OP_FCN_SET_MEMBER);
                return;
            }
            if (opcode == OPCODE_sor) {
                compileRecordSetMembership(elementSlot, appl.getArgs());
                return;
            }
        }
        builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, elementSlot);
        compileExpr(set);
        builder.emit(GpuCheckedTlaIR.OP_MEMBER);
    }

    private void compileRecordSetMembership(final int elementSlot,
            final ExprOrOpArgNode[] fields) {
        builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, elementSlot);
        builder.emit(GpuCheckedTlaIR.OP_RECORD_ARITY_EQ, fields.length);
        for (ExprOrOpArgNode field : fields) {
            if (field.getKind() != ASTConstants.OpApplKind) {
                throw unsupported("record set field is not a pair: " + field);
            }
            final OpApplNode pairNode = (OpApplNode) field;
            if (BuiltInOPs.getOpCode(pairNode.getOperator().getName()) != OPCODE_pair) {
                throw unsupported("record set field is not a pair: " + field);
            }
            final ExprOrOpArgNode[] pair = pairNode.getArgs();
            requireArity(pair, 2, "record set field");
            builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, elementSlot);
            compileExpr(pair[1]);
            builder.emit(GpuCheckedTlaIR.OP_RECORD_FIELD_MEMBER, fieldId(pair[0]));
            builder.emit(GpuCheckedTlaIR.OP_AND);
        }
    }

    private GpuCheckedTlaIRCompiler compilerWithSubstitutions(final Subst[] substitutions) {
        return new GpuCheckedTlaIRCompiler(tool, withSubstitutions(context, substitutions), vars,
                builder, locals, localOps, nextStateReads);
    }

    private GpuCheckedTlaIRCompiler compilerWithLets(final LetInNode let) {
        final Map<SymbolNode, OpDefNode> defs = new HashMap<SymbolNode, OpDefNode>(localOps);
        for (OpDefNode def : let.getLets()) defs.put(def, def);
        return new GpuCheckedTlaIRCompiler(tool, context, vars, builder, locals, defs,
                nextStateReads);
    }

    private GpuCheckedTlaIRCompiler compilerForUserOperator(final OpApplNode appl) {
        final SymbolNode op = appl.getOperator();
        final Object resolved = tool.lookup(op, context, false);
        if (resolved instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) resolved;
            return new GpuCheckedTlaIRCompiler(tool, lazy.con, vars, builder, locals,
                    localOps, nextStateReads);
        }
        final OpDefNode def = resolved instanceof OpDefNode
                ? (OpDefNode) resolved : (OpDefNode) op;
        return new GpuCheckedTlaIRCompiler(tool,
                tool.getOpContext(def, appl.getArgs(), context, true), vars,
                builder, locals, localOps, nextStateReads);
    }

    private SemanticNode userOperatorBody(final OpApplNode appl) {
        final SymbolNode op = appl.getOperator();
        final Object resolved = tool.lookup(op, context, false);
        if (resolved instanceof LazyValue) return ((LazyValue) resolved).expr;
        final OpDefNode lexicalDef = localOps.get(op);
        if (lexicalDef != null) return lexicalDef.getBody();
        return (resolved instanceof OpDefNode ? (OpDefNode) resolved
                : (OpDefNode) op).getBody();
    }

    private void compileLet(final LetInNode node) {
        final Map<SymbolNode, OpDefNode> defs = new HashMap<SymbolNode, OpDefNode>(localOps);
        for (OpDefNode def : node.getLets()) defs.put(def, def);
        final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, context, vars, builder, locals, defs,
                nextStateReads);
        nested.compileExpr(node.getBody());
    }

    private void compileAt(final AtNode node) {
        builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, locals.slot(node.getExceptComponentRef()));
    }

    private void compileTuple(final ExprOrOpArgNode[] args) {
        for (ExprOrOpArgNode arg : args) compileExpr(arg);
        builder.emit(GpuCheckedTlaIR.OP_TUPLE, args.length);
    }

    private void compileCartesian(final ExprOrOpArgNode[] args) {
        if (args.length == 0) {
            throw unsupported("Cartesian product requires at least one set");
        }
        for (ExprOrOpArgNode arg : args) compileExpr(arg);
        builder.emit(GpuCheckedTlaIR.OP_CARTESIAN, args.length);
    }

    private void compileSelectSeq(final ExprOrOpArgNode[] args) {
        requireArity(args, 2, "SelectSeq");
        if (args[1].getKind() != ASTConstants.OpArgKind) {
            throw unsupported("SelectSeq predicate is not an operator argument: " + args[1]);
        }
        final SymbolNode predicateSymbol = ((OpArgNode) args[1]).getOp();
        OpDefNode predicate = localOps.get(predicateSymbol);
        if (predicate == null && predicateSymbol instanceof OpDefNode) {
            predicate = (OpDefNode) predicateSymbol;
        }
        if (predicate == null) {
            final Object bound = context.lookup(predicateSymbol);
            if (bound instanceof OpDefNode) predicate = (OpDefNode) bound;
        }
        if (predicate == null || predicate.getParams().length != 1) {
            throw unsupported("SelectSeq requires a unary statically known predicate: " + args[1]);
        }

        compileExpr(args[0]);
        final int iterationSlot = locals.slot(predicate.getParams()[0]);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_SELECT_SEQ_BEGIN);
        final int bodyStart = builder.currentOffset();
        compileExpr(predicate.getBody());
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_SELECT_SEQ_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(iterationSlot, end));
        builder.patchOperand(next, bodyStart);
    }

    private void compileBoundedChoose(final OpApplNode node) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        final boolean[] tupleFlags = node.isBdedQuantATuple();
        final ExprNode[] bounds = node.getBdedQuantBounds();
        if (formals.length != 1 || tupleFlags.length != 1 || bounds.length != 1
                || formals[0].length == 0 || node.getArgs().length != 1) {
            throw unsupported("malformed bounded CHOOSE: " + node);
        }
        if (!tupleFlags[0] && formals[0].length != 1) {
            throw unsupported("scalar bounded CHOOSE has more than one formal: " + node);
        }
        final int iterationSlot = tupleFlags[0] ? locals.slot(new Object()) : locals.slot(formals[0][0]);
        compileExpr(bounds[0]);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_CHOOSE_BEGIN);
        final int bodyStart = builder.currentOffset();
        if (tupleFlags[0]) bindTupleFormals(iterationSlot, formals[0]);
        compileExpr(node.getArgs()[0]);
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_CHOOSE_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(iterationSlot, end));
        builder.patchOperand(next, bodyStart);
    }

    private void compileUnboundedChoose(final OpApplNode node) {
        // An unbounded CHOOSE has no enumerable candidate domain in the TLA+
        // semantics.  A synthetic opaque value is not a valid implementation:
        // it can make a false predicate appear true and silently change the
        // reachable state graph.  Keep GPU execution restricted to the
        // explicitly bounded form until a finite-universe proof is available.
        throw unsupported("unbounded CHOOSE requires an explicit finite domain; use CHOOSE x \\in S: P(x): " + node);
    }

    private void compileFunctionConstructor(final OpApplNode node) {
        if (node.getArgs().length != 1) throw unsupported("malformed function constructor: " + node);
        final List<BindingDimension> dimensions = bindingDimensions(node);
        if (dimensions.isEmpty()) throw unsupported("function constructor has no finite domain: " + node);
        if (dimensions.size() > 1) {
            compileFunctionPairs(node.getArgs()[0], dimensions, 0);
            builder.emit(GpuCheckedTlaIR.OP_FCN_FROM_PAIRS);
            return;
        }
        final Object iterationKey;
        final BindingDimension dimension = dimensions.get(0);
        compileExpr(dimension.bound);
        iterationKey = dimension.key;
        final int iterationSlot = locals.slot(iterationKey);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_FCN_BEGIN);
        final int bodyStart = builder.currentOffset();
        bindDimension(iterationSlot, dimension);
        compileExpr(node.getArgs()[0]);
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_FCN_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(iterationSlot, end));
        builder.patchOperand(next, bodyStart);
    }

    private void compileFunctionPairs(final SemanticNode body,
            final List<BindingDimension> dimensions, final int index) {
        if (index >= dimensions.size()) {
            for (BindingDimension dimension : dimensions) {
                builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, locals.slot(dimension.key));
            }
            builder.emit(GpuCheckedTlaIR.OP_TUPLE, dimensions.size());
            compileExpr(body);
            builder.emit(GpuCheckedTlaIR.OP_TUPLE, 2);
            return;
        }
        final BindingDimension dimension = dimensions.get(index);
        final int slot = locals.slot(dimension.key);
        compileExpr(dimension.bound);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_MAP_BEGIN);
        final int bodyStart = builder.currentOffset();
        bindDimension(slot, dimension);
        compileFunctionPairs(body, dimensions, index + 1);
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_MAP_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(slot, end));
        builder.patchOperand(next, bodyStart);
        if (index + 1 < dimensions.size()) builder.emit(GpuCheckedTlaIR.OP_UNION);
    }

    private void bindTupleFormals(final int tupleSlot, final FormalParamNode[] formals) {
        for (int i = 0; i < formals.length; i++) {
            builder.emit(GpuCheckedTlaIR.OP_LOAD_LOCAL, tupleSlot);
            emitConstant(IntValue.gen(i + 1));
            builder.emit(GpuCheckedTlaIR.OP_FCN_APPLY);
            builder.emit(GpuCheckedTlaIR.OP_SAVE_LOCAL, locals.slot(formals[i]));
        }
    }

    private void compileDynamicCollection(final OpApplNode node, final boolean map) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        final boolean[] tupleFlags = node.isBdedQuantATuple();
        final ExprNode[] bounds = node.getBdedQuantBounds();
        if (formals.length == 0 || formals.length != tupleFlags.length || formals.length != bounds.length
                || node.getArgs().length != 1) {
            throw unsupported("malformed runtime set operator: " + node);
        }
        if (map) {
            final List<BindingDimension> dimensions = bindingDimensions(node);
            compileMapDimensions(node.getArgs()[0], dimensions, 0);
            return;
        }
        if (formals.length != 1 || formals[0].length == 0
                || (!tupleFlags[0] && formals[0].length != 1)) {
            throw unsupported("set filtering requires one scalar or tuple binding: " + node);
        }
        final Object key = tupleFlags[0] ? new Object() : formals[0][0];
        final int slot = locals.slot(key);
        compileExpr(bounds[0]);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_FILTER_BEGIN);
        final int bodyStart = builder.currentOffset();
        if (tupleFlags[0]) bindTupleFormals(slot, formals[0]);
        compileExpr(node.getArgs()[0]);
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_FILTER_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(slot, end));
        builder.patchOperand(next, bodyStart);
    }

    private void compileMapDimensions(final SemanticNode body, final List<BindingDimension> dimensions,
            final int index) {
        if (index >= dimensions.size()) {
            compileExpr(body);
            return;
        }
        final BindingDimension dimension = dimensions.get(index);
        final int slot = locals.slot(dimension.key);
        compileExpr(dimension.bound);
        final int begin = builder.emitJump(GpuCheckedTlaIR.OP_MAP_BEGIN);
        final int bodyStart = builder.currentOffset();
        bindDimension(slot, dimension);
        compileMapDimensions(body, dimensions, index + 1);
        final int next = builder.emitJump(GpuCheckedTlaIR.OP_MAP_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(slot, end));
        builder.patchOperand(next, bodyStart);
        if (index + 1 < dimensions.size()) builder.emit(GpuCheckedTlaIR.OP_UNION);
    }

    private List<BindingDimension> bindingDimensions(final OpApplNode node) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        final boolean[] tupleFlags = node.isBdedQuantATuple();
        final ExprNode[] bounds = node.getBdedQuantBounds();
        if (formals.length != tupleFlags.length || formals.length != bounds.length) {
            throw unsupported("mismatched finite binding metadata: " + node);
        }
        final List<BindingDimension> dimensions = new ArrayList<BindingDimension>();
        for (int i = 0; i < formals.length; i++) {
            if (formals[i].length == 0) throw unsupported("empty finite binding: " + node);
            if (tupleFlags[i]) {
                dimensions.add(new BindingDimension(bounds[i], formals[i], true));
            } else {
                for (FormalParamNode formal : formals[i]) {
                    dimensions.add(new BindingDimension(bounds[i], new FormalParamNode[] { formal }, false));
                }
            }
        }
        return dimensions;
    }

    private void bindDimension(final int slot, final BindingDimension dimension) {
        if (dimension.tuple) bindTupleFormals(slot, dimension.formals);
    }

    private static final class BindingDimension {
        private final ExprNode bound;
        private final FormalParamNode[] formals;
        private final boolean tuple;
        private final Object key;

        private BindingDimension(final ExprNode bound, final FormalParamNode[] formals, final boolean tuple) {
            this.bound = bound;
            this.formals = formals;
            this.tuple = tuple;
            this.key = tuple ? new Object() : formals[0];
        }
    }

    private static long packLoop(final int slot, final int target) {
        return ((long) slot << 32) | (target & 0xffffffffL);
    }

    private void compileSetEnum(final ExprOrOpArgNode[] args) {
        for (ExprOrOpArgNode arg : args) {
            compileExpr(arg);
        }
        builder.emit(GpuCheckedTlaIR.OP_SET_ENUM, args.length);
    }

    private void compileSetOfRecords(final ExprOrOpArgNode[] args) {
        if (args.length == 0) {
            throw unsupported("empty record set constructor is not in the current GPU subset");
        }
        for (int i = 0; i < args.length; i++) {
            if (args[i].getKind() != ASTConstants.OpApplKind) {
                throw unsupported("record set field is not a pair: " + args[i]);
            }
            final OpApplNode pairNode = (OpApplNode) args[i];
            if (BuiltInOPs.getOpCode(pairNode.getOperator().getName()) != OPCODE_pair) {
                throw unsupported("record set field is not a pair: " + args[i]);
            }
            final ExprOrOpArgNode[] pair = pairNode.getArgs();
            requireArity(pair, 2, "record set field");
            final long field = fieldId(pair[0]);
            compileExpr(pair[1]);
            builder.emit(i == 0 ? GpuCheckedTlaIR.OP_RECORD_SET_ONE : GpuCheckedTlaIR.OP_RECORD_SET_APPEND, field);
        }
    }

    private void compileSetOfFunctions(final ExprOrOpArgNode[] args) {
        requireArity(args, 2, "set of functions");
        compileExpr(args[0]);
        compileExpr(args[1]);
        builder.emit(GpuCheckedTlaIR.OP_SET_OF_FCNS);
    }

    private void compileRecordConstructor(final ExprOrOpArgNode[] args) {
        if (args.length == 0) {
            throw unsupported("empty record constructor is not in the current GPU subset");
        }
        for (int i = 0; i < args.length; i++) {
            if (args[i].getKind() != ASTConstants.OpApplKind) {
                throw unsupported("record constructor field is not a pair: " + args[i]);
            }
            final OpApplNode pairNode = (OpApplNode) args[i];
            if (BuiltInOPs.getOpCode(pairNode.getOperator().getName()) != OPCODE_pair) {
                throw unsupported("record constructor field is not a pair: " + args[i]);
            }
            final ExprOrOpArgNode[] pair = pairNode.getArgs();
            requireArity(pair, 2, "record field");
            final long fieldId = fieldId(pair[0]);
            compileExpr(pair[1]);
            builder.emit(i == 0 ? GpuCheckedTlaIR.OP_RECORD_ONE : GpuCheckedTlaIR.OP_RECORD_APPEND, fieldId);
        }
    }

    private void compileRecordSelect(final ExprOrOpArgNode[] args) {
        requireArity(args, 2, "record select");
        compileExpr(args[0]);
        builder.emit(GpuCheckedTlaIR.OP_RECORD_SELECT, fieldId(args[1]));
    }

    private void compileExcept(final ExprOrOpArgNode[] args) {
        if (args.length < 2) {
            throw unsupported("EXCEPT without updates");
        }
        compileExpr(args[0]);
        for (int i = 1; i < args.length; i++) {
            if (args[i].getKind() != ASTConstants.OpApplKind) {
                throw unsupported("EXCEPT update is not a pair: " + args[i]);
            }
            final OpApplNode pairNode = (OpApplNode) args[i];
            final ExprOrOpArgNode[] pairArgs = pairNode.getArgs();
            requireArity(pairArgs, 2, "EXCEPT update");
            if (pairArgs[0].getKind() != ASTConstants.OpApplKind) {
                throw unsupported("EXCEPT path is not an application: " + pairArgs[0]);
            }
            final ExprOrOpArgNode[] path = ((OpApplNode) pairArgs[0]).getArgs();
            if (path.length == 0) throw unsupported("EXCEPT path is empty");
            for (ExprOrOpArgNode pathElem : path) compileExpr(pathElem);
            final int atSlot = locals.slot(pairNode);
            builder.emit(GpuCheckedTlaIR.OP_EXCEPT_SAVE_AT, packLoop(atSlot, path.length));
            compileExpr(pairArgs[1]);
            builder.emit(GpuCheckedTlaIR.OP_EXCEPT_UPDATE, path.length);
        }
    }

    private long fieldId(final SemanticNode node) {
        final Object value = tool.eval(node, context);
        if (!(value instanceof StringValue)) {
            throw unsupported("record field name is not a string literal: " + node);
        }
        return CheckedValueEncoder.registerSemanticString(((StringValue) value).getVal().toString());
    }

    private void compileBoundedQuantifier(final OpApplNode node, final boolean isExists) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        final boolean[] tupleFlags = node.isBdedQuantATuple();
        final ExprNode[] bounds = node.getBdedQuantBounds();
        if (formals.length == 0 || formals.length != tupleFlags.length
                || formals.length != bounds.length || node.getArgs().length != 1) {
            throw unsupported("malformed bounded quantifier: " + node);
        }
        for (FormalParamNode[] boundFormals : formals) {
            if (boundFormals.length == 0) throw unsupported("bounded quantifier has no formals: " + node);
        }
        if (formals.length == 1 && !tupleFlags[0] && formals[0].length == 1
                && !hasRuntimeBinding(bounds[0])) {
            final Object boundValue = tool.eval(bounds[0], context);
            if (boundValue instanceof Enumerable) {
                final java.util.List<Value> values = ((Enumerable) boundValue).elements().all();
                final FormalParamNode formal = formals[0][0];
                final SemanticNode body = node.getArgs()[0];
                if (values.isEmpty()) {
                    emitConstant(isExists ? BoolValue.ValFalse : BoolValue.ValTrue);
                    return;
                }
                for (int i = 0; i < values.size(); i++) {
                    final Context boundContext = context.cons(formal, values.get(i));
                    final GpuCheckedTlaIRCompiler nested = new GpuCheckedTlaIRCompiler(tool, boundContext, vars, builder,
                            locals, localOps, nextStateReads);
                    nested.compileExpr(body);
                    if (i > 0) builder.emit(isExists ? GpuCheckedTlaIR.OP_OR : GpuCheckedTlaIR.OP_AND);
                }
                return;
            }
        }
        compileRuntimeQuantifier(node, isExists);
    }

    private void compileRuntimeQuantifier(final OpApplNode node, final boolean isExists) {
        compileRuntimeQuantifierBinding(node, isExists, 0, 0);
    }

    private void compileRuntimeQuantifierBinding(final OpApplNode node, final boolean isExists,
            final int boundIndex, final int formalIndex) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        if (boundIndex >= formals.length) {
            compileExpr(node.getArgs()[0]);
            return;
        }

        final boolean tupleBound = node.isBdedQuantATuple()[boundIndex];
        final FormalParamNode[] boundFormals = formals[boundIndex];
        final int iterationSlot;
        if (tupleBound) {
            iterationSlot = locals.slot(new Object());
        } else {
            iterationSlot = locals.slot(boundFormals[formalIndex]);
        }

        compileExpr(node.getBdedQuantBounds()[boundIndex]);
        final int begin = builder.emitJump(isExists ? GpuCheckedTlaIR.OP_EXISTS_BEGIN : GpuCheckedTlaIR.OP_FORALL_BEGIN);
        final int bodyStart = builder.currentOffset();
        if (tupleBound) bindTupleFormals(iterationSlot, boundFormals);

        final boolean moreFormalsInBound = !tupleBound && formalIndex + 1 < boundFormals.length;
        if (moreFormalsInBound) {
            compileRuntimeQuantifierBinding(node, isExists, boundIndex, formalIndex + 1);
        } else {
            compileRuntimeQuantifierBinding(node, isExists, boundIndex + 1, 0);
        }

        final int next = builder.emitJump(isExists ? GpuCheckedTlaIR.OP_EXISTS_NEXT : GpuCheckedTlaIR.OP_FORALL_NEXT);
        final int end = builder.currentOffset();
        builder.patchOperand(begin, packLoop(iterationSlot, end));
        builder.patchOperand(next, bodyStart);
    }

    private boolean hasRuntimeBinding(final SemanticNode node) {
        return hasRuntimeBinding(node, context, false);
    }

    private boolean hasRuntimeBinding(final SemanticNode node, final Context lexicalContext,
            final boolean resolveConstantValues) {
        if (node == null) return false;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return hasRuntimeBinding(substitution.getBody(),
                    withSubstitutions(lexicalContext, substitution.getSubsts()), resolveConstantValues);
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return hasRuntimeBinding(substitution.getBody(),
                    withSubstitutions(lexicalContext, substitution.getSubsts()), resolveConstantValues);
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return hasRuntimeBinding(((LetInNode) node).getBody(), lexicalContext, resolveConstantValues);
        }
        if (node.getKind() == ASTConstants.AtNodeKind) return true;
        if (node.getKind() != ASTConstants.OpApplKind) {
            if (node instanceof SymbolNode) {
                return hasRuntimeSymbol((SymbolNode) node, lexicalContext, resolveConstantValues);
            }
            return false;
        }
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode op = appl.getOperator();
        if (op.getKind() == ASTConstants.VariableDeclKind) return varIndex.containsKey(op.getName());
        if (op.getKind() == ASTConstants.FormalParamKind
                || op.getKind() == ASTConstants.BoundSymbolKind
                || op.getKind() == ASTConstants.ConstantDeclKind) {
            if (hasRuntimeSymbol(op, lexicalContext, resolveConstantValues)) return true;
        }
        if (op.getKind() == ASTConstants.UserDefinedOpKind) {
            final Object bound = lexicalContext.lookup(op);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                return hasRuntimeBinding(lazy.expr, lazy.con, resolveConstantValues);
            }
            if (bound instanceof GpuSubstitution) {
                final GpuSubstitution substitution = (GpuSubstitution) bound;
                return hasRuntimeBinding(substitution.expression, substitution.context, resolveConstantValues);
            }
            if (bound instanceof IValue) return false;
            final OpDefNode def = (OpDefNode) op;
            if (!isDirectOperator(op)) {
                final Context opContext = tool.getOpContext(def, appl.getArgs(), lexicalContext, true);
                if (hasRuntimeBinding(def.getBody(), opContext, resolveConstantValues)) return true;
            }
        }
        // Bounded domains are stored separately from getArgs() in the SANY
        // AST.  They may contain state variables even when the operator body
        // itself has only ordinary expression arguments (for example
        // Cardinality(LET S == {x \in msgs: P(x)} IN S)).
        final ExprNode[] bounds = appl.getBdedQuantBounds();
        if (bounds != null) {
            for (ExprNode bound : bounds) {
                if (hasRuntimeBinding(bound, lexicalContext, resolveConstantValues)) return true;
            }
        }
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            if (hasRuntimeBinding(arg, lexicalContext, resolveConstantValues)) return true;
        }
        return false;
    }

    private boolean hasRuntimeSymbol(final SymbolNode symbol, final Context lexicalContext,
            final boolean resolveConstantValues) {
        if (symbol.getKind() == ASTConstants.VariableDeclKind) {
            return varIndex.containsKey(symbol.getName());
        }
        final Object bound = resolveConstantValues && symbol.getKind() == ASTConstants.ConstantDeclKind
                ? tool.lookup(symbol, lexicalContext, false) : lexicalContext.lookup(symbol);
        if (bound instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) bound;
            return hasRuntimeBinding(lazy.expr, lazy.con, resolveConstantValues);
        }
        if (bound instanceof GpuSubstitution) {
            final GpuSubstitution substitution = (GpuSubstitution) bound;
            return hasRuntimeBinding(substitution.expression, substitution.context, resolveConstantValues);
        }
        if (bound instanceof IValue) return false;
        if (locals.contains(symbol)) return true;
        return bound == null;
    }

    private void compileShortCircuit(final ExprOrOpArgNode[] args, final boolean conjunction) {
        if (args.length == 0) {
            emitConstant(conjunction ? BoolValue.ValTrue : BoolValue.ValFalse);
            return;
        }
        if (conjunction) {
            final List<Integer> falseJumps = new ArrayList<Integer>();
            for (int i = 0; i < args.length - 1; i++) {
                compileExpr(args[i]);
                falseJumps.add(Integer.valueOf(builder.emitJump(GpuCheckedTlaIR.OP_JUMP_IF_FALSE)));
            }
            compileExpr(args[args.length - 1]);
            final int skipFalse = builder.emitJump(GpuCheckedTlaIR.OP_JUMP);
            final int falseOffset = builder.currentOffset();
            emitConstant(BoolValue.ValFalse);
            final int endOffset = builder.currentOffset();
            for (Integer jump : falseJumps) builder.patchOperand(jump.intValue(), falseOffset);
            builder.patchOperand(skipFalse, endOffset);
            return;
        }

        final List<Integer> endJumps = new ArrayList<Integer>();
        for (int i = 0; i < args.length - 1; i++) {
            compileExpr(args[i]);
            final int falsePath = builder.emitJump(GpuCheckedTlaIR.OP_JUMP_IF_FALSE);
            emitConstant(BoolValue.ValTrue);
            endJumps.add(Integer.valueOf(builder.emitJump(GpuCheckedTlaIR.OP_JUMP)));
            builder.patchOperand(falsePath, builder.currentOffset());
        }
        compileExpr(args[args.length - 1]);
        final int endOffset = builder.currentOffset();
        for (Integer jump : endJumps) builder.patchOperand(jump.intValue(), endOffset);
    }

    private void compileConstant(final SemanticNode expr) {
        // Validate substituted runtime expressions before evaluating an empty
        // state, without changing the existing quantifier lowering decisions.
        if ((expr instanceof ExprOrOpArgNode && ((ExprOrOpArgNode) expr).getLevel() > 0)
                || hasRuntimeBinding(expr, context, true)) {
            throw unsupported("unsupported non-constant expression for first GPU IR compiler: " + expr);
        }
        final IValue value = tool.eval(expr, evaluationContext(context));
        try {
            emitConstant(value);
        } catch (UnsupportedOperationException e) {
            throw unsupported("cannot encode constant expression " + expr + " evaluated as "
                    + value.getClass().getName() + ": " + value + " (" + e.getMessage() + ")");
        }
    }

    private void emitConstant(final IValue value) {
        // TLC keeps record products lazy.  Materialize this finite constant
        // during compilation using the existing enumerated-set value ABI.
        final IValue encoded = value instanceof SetOfRcdsValue
                ? ((SetOfRcdsValue) value).toSetEnum() : value;
        builder.emit(GpuCheckedTlaIR.OP_LOAD_CONST, builder.addConstant(encoded));
    }

    private int varIndex(final UniqueString name) {
        final Integer index = varIndex.get(name);
        if (index == null) {
            throw unsupported("unknown state variable: " + name);
        }
        return index.intValue();
    }

    private static void requireArity(final ExprOrOpArgNode[] args, final int expected, final String op) {
        if (args.length != expected) {
            throw new IllegalArgumentException(op + " expects " + expected + " arguments, found " + args.length);
        }
    }

    private static UnsupportedOperationException unsupported(final String message) {
        return new UnsupportedOperationException("GPU TLA+ IR compiler: " + message);
    }
}
