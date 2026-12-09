package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import tla2sany.semantic.ASTConstants;
import tla2sany.semantic.APSubstInNode;
import tla2sany.semantic.ExprOrOpArgNode;
import tla2sany.semantic.FormalParamNode;
import tla2sany.semantic.LetInNode;
import tla2sany.semantic.OpApplNode;
import tla2sany.semantic.OpArgNode;
import tla2sany.semantic.OpDeclNode;
import tla2sany.semantic.OpDefNode;
import tla2sany.semantic.SemanticNode;
import tla2sany.semantic.SymbolNode;
import tla2sany.semantic.SubstInNode;
import tlc2.tool.Action;
import tlc2.tool.BuiltInOPs;
import tlc2.tool.EvalControl;
import tlc2.tool.IContextEnumerator;
import tlc2.tool.ITool;
import tlc2.tool.TLCState;
import tlc2.tool.ToolGlobals;
import tlc2.tool.liveness.ILiveCheck;
import tlc2.tool.liveness.GpuActionLabelDescriptor;
import tlc2.tool.liveness.GpuActionLabelDescriptor.Kind;
import tlc2.tool.liveness.GpuStateLabelDescriptor;
import tlc2.tool.liveness.LiveExprNode;
import tlc2.tool.liveness.OrderOfSolution;
import tlc2.tool.liveness.TBGraph;
import tlc2.tool.liveness.TBGraphNode;
import tlc2.util.Context;
import tlc2.value.impl.Enumerable;
import tlc2.value.impl.LazyValue;
import tlc2.value.impl.TupleValue;
import tlc2.value.impl.Value;
import tlc2.value.impl.ValueEnumeration;
import util.UniqueString;

public final class GpuCheckedTlaSuccessorCompiler implements ToolGlobals {
    private final GpuCheckedRecursiveAnalysis recursiveAnalysis = new GpuCheckedRecursiveAnalysis();

    private static final String ACTION_DOMAIN_PREFIX = System.getProperty(
            "tlc.gpu.generic.action.domain.prefix", "GPU_DOMAIN_");
    private final ITool tool;
    private final Context context;
    private final OpDeclNode[] vars;
    private final String[] varNames;
    private final Map<UniqueString, Integer> varIndex = new HashMap<UniqueString, Integer>();
    private final GpuCheckedTlaSuccessorIR.Builder builder;
    private static final boolean DEBUG = Boolean.getBoolean("tlc.gpu.generic.debug.actions");

    private GpuCheckedTlaSuccessorCompiler(final ITool tool, final Context context, final OpDeclNode[] vars) {
        this(tool, context, vars, null);
    }

    private GpuCheckedTlaSuccessorCompiler(final ITool tool, final Context context, final OpDeclNode[] vars,
            final GpuCheckedTlaSuccessorIR.Builder builder) {
        this.tool = tool;
        this.context = context;
        this.vars = vars;
        this.varNames = new String[vars.length];
        for (int i = 0; i < vars.length; i++) {
            final UniqueString name = vars[i].getName();
            varNames[i] = name.toString();
            varIndex.put(name, Integer.valueOf(i));
        }
        this.builder = builder != null ? builder : new GpuCheckedTlaSuccessorIR.Builder(varNames);
    }

    public static GpuCheckedTlaSuccessorIR compileAction(final ITool tool, final TLCState prototype, final Action action) {
        return compileActions(tool, prototype, new Action[] { action });
    }

    public static GpuCheckedTlaSuccessorIR compileActions(final ITool tool, final TLCState prototype, final Action[] actions) {
        return compileActions(tool, prototype, actions, new Action[0]);
    }

    public static GpuCheckedTlaSuccessorIR compileActions(final ITool tool, final TLCState prototype,
            final Action[] actions, final Action[] invariants) {
        return compileActions(tool, prototype, actions, invariants, new Action[0]);
    }

    public static GpuCheckedTlaSuccessorIR compileActions(final ITool tool,
            final TLCState prototype, final Action[] actions,
            final Action[] invariants, final Action[] actionProperties) {
        return compileActions(tool, prototype, actions, invariants,
                actionProperties, null);
    }

    public static GpuCheckedTlaSuccessorIR compileActions(final ITool tool,
            final TLCState prototype, final Action[] actions,
            final Action[] invariants, final Action[] actionProperties,
            final ILiveCheck liveCheck) {
        return compileActions(tool, prototype, actions, invariants,
                actionProperties, liveCheck, false);
    }

    public static GpuCheckedTlaSuccessorIR compileActions(final ITool tool,
            final TLCState prototype, final Action[] actions,
            final Action[] invariants, final Action[] actionProperties,
            final ILiveCheck liveCheck, final boolean semanticExtensions) {
        final boolean previous = GpuCheckedTlaIRCompiler
                .pushSemanticExtensions(semanticExtensions);
        try {
            return compileActionsInternal(tool, prototype, actions, invariants,
                    actionProperties, liveCheck);
        } finally {
            GpuCheckedTlaIRCompiler.restoreSemanticExtensions(previous);
        }
    }

    private static GpuCheckedTlaSuccessorIR compileActionsInternal(
            final ITool tool, final TLCState prototype, final Action[] actions,
            final Action[] invariants, final Action[] actionProperties,
            final ILiveCheck liveCheck) {
        final OpDeclNode[] vars = prototype.getVars();
        final GpuCheckedTlaSuccessorIR.Builder builder = new GpuCheckedTlaSuccessorIR.Builder(variableNames(vars));
        int rootRelation = -1;
        for (Action action : actions) {
            if (DEBUG) {
                System.out.println("GPU generic compile action: " + action);
            }
            final GpuCheckedTlaSuccessorCompiler compiler = new GpuCheckedTlaSuccessorCompiler(tool, action.con, vars, builder);
            final int relation = compiler.compileRelation(action.pred, action.con);
            rootRelation = rootRelation < 0 ? relation : builder.addUnionRelation(rootRelation, relation);
        }
        if (rootRelation < 0) throw unsupported("no Next actions were provided");
        builder.setRootRelation(rootRelation);
        final List<Action> earlierInvariants = new ArrayList<Action>();
        for (int i = 0; i < invariants.length; i++) {
            try {
                final GpuCheckedTlaIR compiled = GpuCheckedTlaIRCompiler.compileOrderedInvariant(
                        tool, invariants[i].con, vars, invariants[i].pred, earlierInvariants, i);
                builder.addInvariant(compiled, i);
                earlierInvariants.add(invariants[i]);
            } catch (UnsupportedOperationException unsupported) {
                if (DEBUG) {
                    System.out.println("GPU generic invariant " + i
                            + " requires a host fallback: " + unsupported.getMessage());
                }
            }
        }
        final List<GpuCheckedTlaIR> deviceActionProperties = new ArrayList<GpuCheckedTlaIR>();
        if (liveCheck != null) liveCheck.setGpuProvenFalseActionLabels(0L);
        for (int i = 0; i < actionProperties.length; i++) {
            try {
                final GpuCheckedTlaIR property = GpuCheckedTlaIRCompiler.compileAction(
                        tool, prototype, actionProperties[i]);
                builder.addActionProperty(property, i);
                deviceActionProperties.add(property);
            } catch (UnsupportedOperationException unsupported) {
                builder.addHostActionProperty(i);
                if (DEBUG) {
                    System.out.println("GPU generic action property " + i
                            + " requires edge-only host evaluation: "
                            + unsupported.getMessage());
                }
            }
        }
        compileLivenessActions(tool, vars, liveCheck, builder, deviceActionProperties);
        compileLivenessStates(tool, vars, liveCheck, builder);
        builder.setView(GpuCheckedView.compile(tool, vars));
        return builder.build();
    }

    private static void compileLivenessActions(final ITool tool,
            final OpDeclNode[] vars, final ILiveCheck liveCheck,
            final GpuCheckedTlaSuccessorIR.Builder builder,
            final List<GpuCheckedTlaIR> deviceActionProperties) {
        if (liveCheck == null || liveCheck.getNumChecker() == 0
                || !liveCheck.supportsGpuActionLabels()) return;

        final int checkerCount = liveCheck.getNumChecker();
        final int[] offsets = new int[checkerCount + 1];
        final List<GpuCheckedTlaIR> labels = new ArrayList<GpuCheckedTlaIR>();
        long weakFairMask = 0L;
        long provenFalseActions = 0L;
        NextActionCoverage coverage = null;
        try {
            for (int checker = 0; checker < checkerCount; checker++) {
                final OrderOfSolution solution = liveCheck.getChecker(checker)
                        .getSolution();
                for (LiveExprNode label : solution.getCheckAction()) {
                    final GpuActionLabelDescriptor action =
                            GpuActionLabelDescriptor.classify(label);
                    if (action == null) return;
                    if (action.kind() == Kind.WEAK_FAIR
                            && !isWholeNextAction(tool, action.body())) {
                        if (coverage == null) {
                            coverage = new NextActionCoverage(tool, vars);
                        }
                        if (!coverage.includes(action.body(), action.context())) {
                            if (DEBUG) {
                                System.out.println("GPU weak-fairness action is not provably covered by Next");
                            }
                            return;
                        }
                    }
                    labels.add(GpuCheckedTlaIRCompiler.compileLivenessAction(
                            tool, vars, action.context(), action.body(),
                            action.subscript(), action.isBoxAction(),
                            action.kind() == Kind.NEGATED));
                    if (labels.size() > Long.SIZE) return;
                    if (action.kind() == Kind.NEGATED && action.isBoxAction()
                            && action.subscript() != null) {
                        final GpuCheckedTlaIR positive = GpuCheckedTlaIRCompiler.compileLivenessAction(
                                tool, vars, action.context(), action.body(), action.subscript(), true);
                        for (GpuCheckedTlaIR property : deviceActionProperties) {
                            if (java.util.Arrays.equals(positive.program(), property.program())
                                    && java.util.Arrays.equals(positive.constantHeap(), property.constantHeap())
                                    && java.util.Arrays.equals(positive.variableNames(), property.variableNames())) {
                                provenFalseActions |= 1L << (labels.size() - 1);
                                break;
                            }
                        }
                    }
                    if (action.kind() == Kind.WEAK_FAIR) {
                        weakFairMask |= 1L << (labels.size() - 1);
                    }
                }
                offsets[checker + 1] = labels.size();
            }
        } catch (UnsupportedOperationException unsupported) {
            if (DEBUG) {
                System.out.println("GPU liveness labels require host action evaluation: "
                        + unsupported.getMessage());
            }
            return;
        }
        for (GpuCheckedTlaIR label : labels) builder.addLivenessAction(label);
        builder.setLivenessLayout(offsets, weakFairMask,
                liveCheck.supportsGpuCsrEdges());
        liveCheck.setGpuProvenFalseActionLabels(provenFalseActions);
    }

    private static void compileLivenessStates(final ITool tool,
            final OpDeclNode[] vars, final ILiveCheck liveCheck,
            final GpuCheckedTlaSuccessorIR.Builder builder) {
        if (liveCheck == null || liveCheck.getNumChecker() == 0
                || !liveCheck.supportsGpuCsrEdges()) return;

        final int checkerCount = liveCheck.getNumChecker();
        final List<List<GpuStateLabelDescriptor>> checkState =
                new ArrayList<List<GpuStateLabelDescriptor>>(checkerCount);
        final List<List<GpuStateLabelDescriptor[]>> tableau =
                new ArrayList<List<GpuStateLabelDescriptor[]>>(checkerCount);
        int labelCount = 0;
        for (int checker = 0; checker < checkerCount; checker++) {
            final OrderOfSolution solution = liveCheck.getChecker(checker)
                    .getSolution();
            final List<GpuStateLabelDescriptor> stateLabels =
                    new ArrayList<GpuStateLabelDescriptor>();
            for (LiveExprNode state : solution.getCheckState()) {
                final GpuStateLabelDescriptor descriptor =
                        GpuStateLabelDescriptor.classify(state);
                if (descriptor == null) return;
                stateLabels.add(descriptor);
                labelCount++;
            }
            checkState.add(stateLabels);

            final List<GpuStateLabelDescriptor[]> nodeLabels =
                    new ArrayList<GpuStateLabelDescriptor[]>();
            if (solution.hasTableau()) {
                final TBGraph graph = solution.getTableau();
                for (int node = 0; node < graph.size(); node++) {
                    final TBGraphNode tableauNode = graph.getNode(node);
                    final GpuStateLabelDescriptor[] descriptors =
                            tableauNode.getGpuStateLabelDescriptors();
                    if (descriptors == null) return;
                    nodeLabels.add(descriptors);
                    labelCount += descriptors.length;
                }
            }
            tableau.add(nodeLabels);
        }
        if (labelCount > Long.SIZE) {
            if (DEBUG) {
                System.out.println("GPU liveness state labels require "
                        + labelCount + " bits; compact CSR supports at most 64");
            }
            return;
        }

        final int[] checkerOffsets = new int[checkerCount + 1];
        final long[][] tableauMasks = new long[checkerCount][];
        int bit = 0;
        try {
            for (int checker = 0; checker < checkerCount; checker++) {
                checkerOffsets[checker] = bit;
                for (GpuStateLabelDescriptor descriptor
                        : checkState.get(checker)) {
                    compileLivenessState(tool, vars, descriptor, builder);
                    bit++;
                }
                checkerOffsets[checker + 1] = bit;
            }
            for (int checker = 0; checker < checkerCount; checker++) {
                final List<GpuStateLabelDescriptor[]> nodes =
                        tableau.get(checker);
                final long[] masks = new long[nodes.size()];
                for (int node = 0; node < nodes.size(); node++) {
                    long mask = 0L;
                    for (GpuStateLabelDescriptor descriptor
                            : nodes.get(node)) {
                        compileLivenessState(tool, vars, descriptor, builder);
                        mask |= 1L << bit;
                        bit++;
                    }
                    masks[node] = mask;
                }
                tableauMasks[checker] = masks;
            }
        } catch (UnsupportedOperationException unsupported) {
            builder.clearLivenessStateLabels();
            if (DEBUG) {
                System.out.println("GPU liveness state labels require host evaluation: "
                        + unsupported.getMessage());
            }
            return;
        }
        builder.setLivenessStateLayout(checkerOffsets, tableauMasks, true);
    }

    private static void compileLivenessState(final ITool tool,
            final OpDeclNode[] vars,
            final GpuStateLabelDescriptor descriptor,
            final GpuCheckedTlaSuccessorIR.Builder builder) {
        switch (descriptor.kind()) {
        case CONSTANT:
            builder.addLivenessStateExpression(
                    GpuCheckedTlaIRCompiler.compileBooleanConstant(
                            variableNames(vars), descriptor.constant()));
            return;
        case EXPRESSION:
            final EnabledStateLabel enabled = unwrapEnabledStateLabel(tool,
                    descriptor.body(), descriptor.context(),
                    descriptor.isNegated());
            if (enabled != null) {
                final GpuCheckedTlaSuccessorCompiler relationCompiler =
                        new GpuCheckedTlaSuccessorCompiler(tool,
                                enabled.context, vars, builder);
                builder.addLivenessStateRelation(
                        relationCompiler.compileRelation(enabled.action,
                                enabled.context),
                        enabled.negate);
                return;
            }
            builder.addLivenessStateExpression(
                    GpuCheckedTlaIRCompiler.compileStatePredicate(tool,
                            descriptor.context(), vars, descriptor.body(),
                            descriptor.isNegated()));
            return;
        case ENABLED:
            if (descriptor.subscript() != null) {
                if (descriptor.isBoxAction()) {
                    builder.addLivenessStateExpression(
                            GpuCheckedTlaIRCompiler.compileBooleanConstant(
                                    variableNames(vars),
                                    !descriptor.isNegated()));
                } else {
                    final GpuCheckedTlaSuccessorCompiler relationCompiler =
                            new GpuCheckedTlaSuccessorCompiler(tool,
                                    descriptor.context(), vars, builder);
                    builder.addLivenessStateRelation(
                            relationCompiler.compileNonStutteringRelation(
                                    descriptor.body(), descriptor.subscript(),
                                    descriptor.context()),
                            descriptor.isNegated());
                }
                return;
            }
            final GpuCheckedTlaSuccessorCompiler compiler =
                    new GpuCheckedTlaSuccessorCompiler(tool,
                            descriptor.context(), vars, builder);
            builder.addLivenessStateRelation(
                    compiler.compileRelation(descriptor.body(),
                            descriptor.context()),
                    descriptor.isNegated());
            return;
        default:
            throw unsupported("unknown liveness state-label kind");
        }
    }

    /**
     * Liveness normalization sometimes keeps ENABLED in an LNStateAST instead
     * of creating LNStateEnabled.  Peel only transparent wrappers here; a
     * relation label is valid only when ENABLED is the complete predicate.
     */
    private static EnabledStateLabel unwrapEnabledStateLabel(final ITool tool,
            final SemanticNode input, final Context lexicalContext,
            final boolean negate) {
        if (input == null) return null;
        if (input.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) input;
            return unwrapEnabledStateLabel(tool, substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext,
                            substitution.getSubsts()),
                    negate);
        }
        if (input.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) input;
            return unwrapEnabledStateLabel(tool, substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext,
                            substitution.getSubsts()),
                    negate);
        }
        if (input.getKind() == ASTConstants.LetInKind) {
            return unwrapEnabledStateLabel(tool,
                    ((LetInNode) input).getBody(), lexicalContext, negate);
        }
        if (input.getKind() != ASTConstants.OpApplKind) return null;

        final OpApplNode application = (OpApplNode) input;
        final SymbolNode operator = application.getOperator();
        final ExprOrOpArgNode[] arguments = application.getArgs();
        if (operator.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(operator)) {
            final OpDefNode definition = (OpDefNode) operator;
            return unwrapEnabledStateLabel(tool, definition.getBody(),
                    tool.getOpContext(definition, arguments, lexicalContext,
                            true),
                    negate);
        }

        final int opcode = BuiltInOPs.getOpCode(operator.getName());
        if (opcode == OPCODE_nop && arguments.length == 1) {
            return unwrapEnabledStateLabel(tool, arguments[0], lexicalContext,
                    negate);
        }
        if (opcode == OPCODE_lnot && arguments.length == 1) {
            return unwrapEnabledStateLabel(tool, arguments[0], lexicalContext,
                    !negate);
        }
        if (opcode == OPCODE_enabled && arguments.length == 1) {
            return new EnabledStateLabel(arguments[0], lexicalContext, negate);
        }
        return null;
    }

    private static final class EnabledStateLabel {
        private final SemanticNode action;
        private final Context context;
        private final boolean negate;

        private EnabledStateLabel(final SemanticNode action,
                final Context context, final boolean negate) {
            this.action = action;
            this.context = context;
            this.negate = negate;
        }
    }

    private static boolean isWholeNextAction(final ITool tool,
            final SemanticNode fairnessBody) {
        final Action next = tool.getNextStateSpec();
        if (next == null) return false;
        return unwrapZeroArityOperator(fairnessBody)
                == unwrapZeroArityOperator(next.pred);
    }

    private static SemanticNode unwrapZeroArityOperator(
            final SemanticNode input) {
        SemanticNode node = input;
        while (node != null && node.getKind() == ASTConstants.OpApplKind) {
            final OpApplNode appl = (OpApplNode) node;
            if (appl.getArgs().length != 0
                    || appl.getOperator().getKind()
                            != ASTConstants.UserDefinedOpKind) {
                break;
            }
            node = ((OpDefNode) appl.getOperator()).getBody();
        }
        return node;
    }

    /**
     * Enabled masks can be accumulated from Next edges only when every fair
     * action is a subrelation of Next. This is a startup-only sufficient proof:
     * specialize finite existential alternatives and compare their value IR.
     * A guard may narrow the fair action; never discard a guard in Next.
     */
    private static final class NextActionCoverage {
        private final GpuCheckedTlaSuccessorCompiler compiler;
        private final List<GpuCheckedTlaIR> alternatives =
                new ArrayList<GpuCheckedTlaIR>();
        private int remaining = 4096;

        private NextActionCoverage(final ITool tool, final OpDeclNode[] vars) {
            compiler = new GpuCheckedTlaSuccessorCompiler(tool, Context.Empty, vars);
            final Action next = tool.getNextStateSpec();
            if (next != null) collect(next.pred, next.con);
        }

        private Atom unwrap(final SemanticNode input, final Context context) {
            SemanticNode node = input;
            Context lexicalContext = context;
            while (true) {
                if (--remaining < 0) throw unsupported("fairness coverage exceeds the startup proof limit");
                if (node.getKind() == ASTConstants.SubstInKind) {
                    final SubstInNode subst = (SubstInNode) node;
                    lexicalContext = GpuCheckedTlaIRCompiler.withSubstitutions(
                            lexicalContext, subst.getSubsts());
                    node = subst.getBody();
                } else if (node.getKind() == ASTConstants.APSubstInKind) {
                    final APSubstInNode subst = (APSubstInNode) node;
                    lexicalContext = GpuCheckedTlaIRCompiler.withSubstitutions(
                            lexicalContext, subst.getSubsts());
                    node = subst.getBody();
                } else if (node.getKind() == ASTConstants.LetInKind) {
                    node = ((LetInNode) node).getBody();
                } else if (node.getKind() == ASTConstants.OpApplKind) {
                    final OpApplNode appl = (OpApplNode) node;
                    final SymbolNode op = appl.getOperator();
                    if (op.getKind() == ASTConstants.UserDefinedOpKind
                            && !GpuCheckedTlaIRCompiler.isDirectOperator(op)) {
                        if (((OpDefNode) op).getInRecursive()) break;
                        final OpDefNode def = nonRecursive((OpDefNode) op);
                        lexicalContext = compiler.tool.getOpContext(def,
                                appl.getArgs(), lexicalContext, true);
                        node = def.getBody();
                    } else if (BuiltInOPs.getOpCode(op.getName()) == OPCODE_nop) {
                        node = appl.getArgs()[0];
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            return new Atom(node, lexicalContext);
        }

        private void collect(final SemanticNode input, final Context context) {
            final Atom atom = unwrap(input, context);
            try {
                alternatives.add(GpuCheckedTlaIRCompiler.compileLivenessAction(
                        compiler.tool, compiler.vars, atom.context, atom.node, null, false));
            } catch (UnsupportedOperationException unsupported) {
                // An unsupported union can still have supported alternatives.
            }
            if (atom.node.getKind() != ASTConstants.OpApplKind) return;
            final OpApplNode appl = (OpApplNode) atom.node;
            final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
            if (opcode == OPCODE_lor || opcode == OPCODE_dl) {
                for (ExprOrOpArgNode arg : appl.getArgs()) collect(arg, atom.context);
            } else if (opcode == OPCODE_be) {
                for (SemanticNode bound : appl.getBdedQuantBounds()) {
                    if (compiler.dynamicDomain(bound, atom.context)) return;
                }
                final IContextEnumerator contexts = compiler.tool.contexts(appl,
                        atom.context, TLCState.Empty, TLCState.Empty, EvalControl.Clear);
                Context binding;
                while ((binding = contexts.nextElement()) != null) {
                    collect(appl.getArgs()[0], binding);
                }
            }
        }

        private boolean includes(final SemanticNode input, final Context context) {
            final Atom atom = unwrap(input, context);
            try {
                final GpuCheckedTlaIR candidate = GpuCheckedTlaIRCompiler.compileLivenessAction(
                        compiler.tool, compiler.vars, atom.context, atom.node, null, false);
                for (GpuCheckedTlaIR alternative : alternatives) {
                    if (Arrays.equals(candidate.program(), alternative.program())
                            && Arrays.equals(candidate.constantHeap(), alternative.constantHeap())) return true;
                }
            } catch (UnsupportedOperationException unsupported) {
                // Try a covered conjunct instead of assuming this relation is included.
            }
            if (atom.node.getKind() != ASTConstants.OpApplKind) return false;
            final OpApplNode appl = (OpApplNode) atom.node;
            final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
            if (opcode == OPCODE_land || opcode == OPCODE_cl) {
                for (ExprOrOpArgNode arg : appl.getArgs()) {
                    if (includes(arg, atom.context)) return true;
                }
            } else if (opcode == OPCODE_lor || opcode == OPCODE_dl) {
                for (ExprOrOpArgNode arg : appl.getArgs()) {
                    if (!includes(arg, atom.context)) return false;
                }
                return true;
            }
            return false;
        }
    }

    public static GpuCheckedTlaSuccessorIR compile(final ITool tool, final Context context, final OpDeclNode[] vars,
            final SemanticNode nextPredicate) {
        final GpuCheckedTlaSuccessorCompiler compiler = new GpuCheckedTlaSuccessorCompiler(tool, context, vars);
        compiler.builder.setRootRelation(compiler.compileRelation(nextPredicate, context));
        return compiler.builder.build();
    }

    private int compileRelation(final SemanticNode node, final Context lexicalContext) {
        if (node == null) throw unsupported("null action relation");
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return compileRelation(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return compileRelation(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return compileRelation(((LetInNode) node).getBody(), lexicalContext);
        }
        if (node.getKind() == ASTConstants.OpApplKind) {
            final OpApplNode appl = (OpApplNode) node;
            final SymbolNode op = appl.getOperator();
            final ExprOrOpArgNode[] args = appl.getArgs();
            if (op.getKind() == ASTConstants.UserDefinedOpKind
                    && !GpuCheckedTlaIRCompiler.isDirectOperator(op)) {
                if (((OpDefNode) op).getInRecursive()) {
                if (((OpDefNode) op).getLevel() > 1) throw unsupported("recursive action relation is not supported: " + ((OpDefNode) op).getName());
                return compileBasicRelation(expandPredicate(node, lexicalContext, singletonPlan(new BranchPlan())));
            }
            final OpDefNode def = nonRecursive((OpDefNode) op);
                return compileRelation(def.getBody(), tool.getOpContext(def, args, lexicalContext, true));
            }
            final int opcode = BuiltInOPs.getOpCode(op.getName());
            if (opcode == OPCODE_nop) {
                if (args.length != 1) throw unsupported("subexpression wrapper expects one argument: " + node);
                return compileRelation(args[0], lexicalContext);
            }
            if (opcode == OPCODE_lor || opcode == OPCODE_dl) {
                int relation = -1;
                for (ExprOrOpArgNode arg : args) {
                    final int child = compileRelation(arg, lexicalContext);
                    relation = relation < 0 ? child : builder.addUnionRelation(relation, child);
                }
                if (relation < 0) throw unsupported("empty action disjunction: " + node);
                return relation;
            }
            if (opcode == OPCODE_cdot) {
                if (args.length != 2) throw unsupported("action composition expects two actions: " + node);
                return builder.addComposeRelation(compileRelation(args[0], lexicalContext),
                        compileRelation(args[1], lexicalContext));
            }
            if (opcode == OPCODE_sa) {
                if (args.length != 2) throw unsupported("[A]_v expects an action and subscript: " + node);
                final int action = compileRelation(args[0], lexicalContext);
                final BranchPlan unchanged = new BranchPlan();
                unchanged.unchangedTargets.add(new Atom(args[1], lexicalContext));
                return builder.addUnionRelation(action, compileBasicRelation(singletonPlan(unchanged)));
            }
            if (opcode == OPCODE_aa && containsComposition(args[0], lexicalContext)) {
                throw unsupported("<<A>>_v around a composed relation requires a cross-stage final-state filter: "
                        + node);
            }
        }
        final List<BranchPlan> initial = new ArrayList<BranchPlan>();
        initial.add(new BranchPlan());
        return compileBasicRelation(expandPredicate(node, lexicalContext, initial));
    }

    private int compileBasicRelation(final List<BranchPlan> branches) {
        final int firstBranch = builder.branchCount();
        for (BranchPlan branch : branches) {
            final int branchIndex = builder.beginBranch();
            compileBranch(branch);
            builder.endBranch(branchIndex);
        }
        return builder.addBasicRelation(firstBranch, builder.branchCount() - firstBranch);
    }

    private int compileNonStutteringRelation(final SemanticNode action,
            final SemanticNode subscript, final Context lexicalContext) {
        if (containsComposition(action, lexicalContext)) {
            throw unsupported("ENABLED <<A>>_v around composition requires a final-state filter");
        }
        final List<BranchPlan> branches = expandPredicate(action, lexicalContext,
                singletonPlan(new BranchPlan()));
        for (BranchPlan branch : branches) {
            branch.changedTargets.add(new Atom(subscript, lexicalContext));
        }
        return compileBasicRelation(branches);
    }

    private static List<BranchPlan> singletonPlan(final BranchPlan plan) {
        final List<BranchPlan> initial = new ArrayList<BranchPlan>();
        initial.add(plan);
        return initial;
    }

    private static String[] variableNames(final OpDeclNode[] vars) {
        final String[] names = new String[vars.length];
        for (int i = 0; i < vars.length; i++) {
            names[i] = vars[i].getName().toString();
        }
        return names;
    }

    /**
     * Normalizes an action predicate into disjunctive branch plans before any
     * GPU instructions are emitted. Named actions are inlined, conjunction
     * builds a Cartesian product, disjunction creates alternatives, and finite
     * bounded exists quantifiers instantiate formals in the TLC context.
     */
    private List<BranchPlan> expandPredicate(final SemanticNode node, final Context lexicalContext,
            final List<BranchPlan> input) {
        if (node == null || input.isEmpty()) return input;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return expandPredicate(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), input);
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return expandPredicate(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), input);
        }
        // Keep action-level LET expansion consistent with TLC successor enumeration.
        if (node.getKind() == ASTConstants.LetInKind) {
            return expandPredicate(((LetInNode) node).getBody(), lexicalContext, input);
        }
        if (node.getKind() != ASTConstants.OpApplKind) return appendAtom(input, node, lexicalContext);

        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode op = appl.getOperator();
        final ExprOrOpArgNode[] args = appl.getArgs();
        if (op.getKind() == ASTConstants.ConstantDeclKind
                || op.getKind() == ASTConstants.FormalParamKind) {
            final OpDefNode substituted = substitutedOperator(op, lexicalContext);
            if (substituted != null) {
                return expandPredicate(substituted.getBody(),
                        tool.getOpContext(substituted, args, lexicalContext, true), input);
            }
        }
        if (op.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(op)) {
            if (((OpDefNode) op).getInRecursive()) {
                if (((OpDefNode) op).getLevel() > 1) throw unsupported("recursive action relation is not supported: " + ((OpDefNode) op).getName());
                return appendAtom(input, node, lexicalContext);
            }
            final OpDefNode def = nonRecursive((OpDefNode) op);
            return expandPredicate(def.getBody(), tool.getOpContext(def, args, lexicalContext, true), input);
        }

        final int opcode = BuiltInOPs.getOpCode(op.getName());
        if (opcode == OPCODE_nop) {
            if (args.length != 1) throw unsupported("subexpression wrapper expects one argument: " + node);
            return expandPredicate(args[0], lexicalContext, input);
        }
        if (opcode == OPCODE_sa || opcode == OPCODE_aa) {
            if (args.length != 2) {
                throw unsupported((opcode == OPCODE_sa ? "[A]_v" : "<<A>>_v")
                        + " expects an action and a variable tuple: " + node);
            }
            final List<BranchPlan> actionBranches = expandPredicate(args[0], lexicalContext, copyPlans(input));
            if (opcode == OPCODE_sa) {
                final List<BranchPlan> unchangedBranches = copyPlans(input);
                for (BranchPlan plan : unchangedBranches) {
                    plan.unchangedTargets.add(new Atom(args[1], lexicalContext));
                }
                actionBranches.addAll(unchangedBranches);
            } else {
                for (BranchPlan plan : actionBranches) {
                    plan.changedTargets.add(new Atom(args[1], lexicalContext));
                }
            }
            return actionBranches;
        }
        if (opcode == OPCODE_enabled) {
            if (args.length != 1) throw unsupported("ENABLED expects one action: " + node);
            final int relation = compileRelation(args[0], lexicalContext);
            for (BranchPlan plan : input) plan.relationPredicates.add(new RelationPredicate(relation, true));
            return input;
        }
        if (opcode == OPCODE_cdot) {
            throw unsupported("action composition must form a relation term, not be embedded in a basic action atom: " + node);
        }
        if (opcode == OPCODE_ue || opcode == OPCODE_uf) {
            throw unsupported("unbounded quantifiers require an explicit finite universe: " + node);
        }
        if (opcode == OPCODE_sf || opcode == OPCODE_wf || opcode == OPCODE_te || opcode == OPCODE_tf
                || opcode == OPCODE_leadto || opcode == OPCODE_arrow || opcode == OPCODE_box
                || opcode == OPCODE_diamond) {
            throw unsupported("temporal/fairness formulas are handled by the TLC host engine, not the GPU successor relation: "
                    + node);
        }
        if (opcode == OPCODE_lor || opcode == OPCODE_dl) {
            final List<BranchPlan> output = new ArrayList<BranchPlan>();
            for (ExprOrOpArgNode arg : args) {
                output.addAll(expandPredicate(arg, lexicalContext, copyPlans(input)));
            }
            return output;
        }
        if (opcode == OPCODE_land || opcode == OPCODE_cl) {
            List<BranchPlan> output = input;
            for (ExprOrOpArgNode arg : args) {
                output = expandPredicate(arg, lexicalContext, output);
                if (output.isEmpty()) break;
            }
            return output;
        }
        if (opcode == OPCODE_ite) {
            if (args.length != 3) throw unsupported("IF THEN ELSE expects three arguments: " + node);
            final List<BranchPlan> thenInput = copyPlans(input);
            for (BranchPlan plan : thenInput) {
                plan.guards.add(new Guard(args[0], lexicalContext, true));
            }
            final List<BranchPlan> elseInput = copyPlans(input);
            for (BranchPlan plan : elseInput) {
                plan.guards.add(new Guard(args[0], lexicalContext, false));
            }
            final List<BranchPlan> output = expandPredicate(args[1], lexicalContext, thenInput);
            output.addAll(expandPredicate(args[2], lexicalContext, elseInput));
            return output;
        }
        if (opcode == OPCODE_be) return expandBoundedExists(appl, lexicalContext, input);
        if (opcode == OPCODE_lnot && args.length == 1 && args[0].getKind() == ASTConstants.OpApplKind) {
            final OpApplNode enabled = (OpApplNode) args[0];
            if (BuiltInOPs.getOpCode(enabled.getOperator().getName()) == OPCODE_enabled
                    && enabled.getArgs().length == 1) {
                final int relation = compileRelation(enabled.getArgs()[0], lexicalContext);
                for (BranchPlan plan : input) plan.relationPredicates.add(new RelationPredicate(relation, false));
                return input;
            }
        }
        return appendAtom(input, node, lexicalContext);
    }

    private List<BranchPlan> expandBoundedExists(final OpApplNode node, final Context lexicalContext,
            final List<BranchPlan> input) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        final boolean[] tupleFlags = node.isBdedQuantATuple();
        final tla2sany.semantic.ExprNode[] bounds = node.getBdedQuantBounds();
        if (formals.length != bounds.length || tupleFlags.length != bounds.length || node.getArgs().length != 1) {
            throw unsupported("malformed bounded existential: " + node);
        }
        if (bounds.length == 0) throw unsupported("bounded existential has no bounds: " + node);
        for (int i = 0; i < formals.length; i++) {
            if (formals[i].length == 0) throw unsupported("bounded existential has an empty binding: " + node);
        }
        return expandBoundedExistsBinding(node, lexicalContext, input, 0, 0);
    }

    private List<BranchPlan> expandBoundedExistsBinding(final OpApplNode node,
            final Context bindingContext, final List<BranchPlan> input,
            final int boundIndex, final int formalIndex) {
        final FormalParamNode[][] formals = node.getBdedQuantSymbolLists();
        if (boundIndex >= formals.length) {
            return expandPredicate(node.getArgs()[0], bindingContext, input);
        }

        final tla2sany.semantic.ExprNode bound = node.getBdedQuantBounds()[boundIndex];
        final boolean tupleBinding = node.isBdedQuantATuple()[boundIndex];
        final FormalParamNode formal = formals[boundIndex][formalIndex];
        final int nextBoundIndex = formalIndex + 1 < formals[boundIndex].length
                ? boundIndex : boundIndex + 1;
        final int nextFormalIndex = formalIndex + 1 < formals[boundIndex].length
                ? formalIndex + 1 : 0;

        if (dynamicDomain(bound, bindingContext)) {
            final boolean nested = !input.isEmpty()
                    && dependsOnDynamicBinding(bound, bindingContext, input.get(0).dynamicBindings);
            final List<BranchPlan> plans = copyPlans(input);
            for (BranchPlan plan : plans) {
                plan.dynamicBindings.add(tupleBinding
                        ? new DynamicBinding(formals[boundIndex], bound, bindingContext, nested)
                        : new DynamicBinding(formal, bound, bindingContext, nested));
            }
            if (tupleBinding) {
                return expandBoundedExistsBinding(node, bindingContext, plans, boundIndex + 1, 0);
            }
            return expandBoundedExistsBinding(node, bindingContext, plans,
                    nextBoundIndex, nextFormalIndex);
        }

        final Object domain = tool.eval(bound,
                GpuCheckedTlaIRCompiler.evaluationContext(bindingContext));
        if (!(domain instanceof Enumerable)) {
            throw unsupported("bounded existential domain is not finite/enumerable: " + bound);
        }
        final List<BranchPlan> output = new ArrayList<BranchPlan>();
        final ValueEnumeration values = ((Enumerable) domain).elements();
        Value value;
        while ((value = values.nextElement()) != null) {
            if (tupleBinding) {
                final TupleValue tuple = (TupleValue) value.toTuple();
                if (tuple == null || tuple.size() != formals[boundIndex].length) {
                    throw unsupported("tuple-bound existential domain contains a non-matching value: " + value);
                }
                Context nextContext = bindingContext;
                for (int i = 0; i < formals[boundIndex].length; i++) {
                    nextContext = nextContext.cons(formals[boundIndex][i], tuple.elems[i]);
                }
                output.addAll(expandBoundedExistsBinding(node, nextContext, copyPlans(input),
                        boundIndex + 1, 0));
                continue;
            }
            final Context nextContext = bindingContext.cons(formal, value);
            output.addAll(expandBoundedExistsBinding(node, nextContext, copyPlans(input),
                    nextBoundIndex, nextFormalIndex));
        }
        return output;
    }

    private boolean containsComposition(final SemanticNode node, final Context lexicalContext) {
        if (node == null) return false;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return containsComposition(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return containsComposition(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return containsComposition(((LetInNode) node).getBody(), lexicalContext);
        }
        if (node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode operator = appl.getOperator();
        if (operator.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(operator)) {
            if (((OpDefNode) operator).getInRecursive()) return recursiveAnalysis.of(((OpDefNode) operator)).composition;
            final OpDefNode def = nonRecursive((OpDefNode) operator);
            return containsComposition(def.getBody(),
                    tool.getOpContext(def, appl.getArgs(), lexicalContext, true));
        }
        if (BuiltInOPs.getOpCode(operator.getName()) == OPCODE_cdot) return true;
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            if (containsComposition(arg, lexicalContext)) return true;
        }
        return false;
    }

    private boolean dependsOnDynamicBinding(final SemanticNode node, final Context lexicalContext,
            final List<DynamicBinding> bindings) {
        if (node == null || bindings.isEmpty()) return false;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return dependsOnDynamicBinding(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), bindings);
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return dependsOnDynamicBinding(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), bindings);
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return dependsOnDynamicBinding(((LetInNode) node).getBody(), lexicalContext, bindings);
        }
        if (node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode operator = appl.getOperator();
        if (operator.getKind() == ASTConstants.FormalParamKind
                || operator.getKind() == ASTConstants.BoundSymbolKind) {
            final Object bound = lexicalContext.lookup(operator);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                return dependsOnDynamicBinding(lazy.expr, lazy.con, bindings);
            }
            if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
                final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                        (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
                return dependsOnDynamicBinding(substitution.expression, substitution.context, bindings);
            }
            if (bound == null) {
                for (DynamicBinding binding : bindings) {
                    if (binding.bindingKey == operator) return true;
                    if (binding.tupleFormals != null) {
                        for (FormalParamNode formal : binding.tupleFormals) {
                            if (formal == operator) return true;
                        }
                    }
                }
            }
        }
        if (operator.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(operator)) {
            if (((OpDefNode) operator).getInRecursive()) {
                final GpuCheckedRecursiveAnalysis.Summary summary = recursiveAnalysis.of(((OpDefNode) operator));
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) operator), appl.getArgs(), summary, false))
                    if (dependsOnDynamicBinding(dependency, lexicalContext, bindings)) return true;
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) operator), appl.getArgs(), summary, true))
                    if (dependsOnDynamicBinding(dependency, lexicalContext, bindings)) return true;
                return false;
            }
            final OpDefNode def = nonRecursive((OpDefNode) operator);
            return dependsOnDynamicBinding(def.getBody(),
                    tool.getOpContext(def, appl.getArgs(), lexicalContext, true), bindings);
        }
        final tla2sany.semantic.ExprNode[] bounds = appl.getBdedQuantBounds();
        if (bounds != null) {
            for (tla2sany.semantic.ExprNode bound : bounds) {
                if (dependsOnDynamicBinding(bound, lexicalContext, bindings)) return true;
            }
        }
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            if (dependsOnDynamicBinding(arg, lexicalContext, bindings)) return true;
        }
        return false;
    }

    private boolean dynamicDomain(final SemanticNode node, final Context lexicalContext) {
        if (node == null) return false;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return dynamicDomain(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return dynamicDomain(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return dynamicDomain(((LetInNode) node).getBody(), lexicalContext);
        }
        if (node.getKind() == ASTConstants.AtNodeKind) return true;
        if (node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode op = appl.getOperator();
        if (op.getKind() == ASTConstants.VariableDeclKind) return varIndex.containsKey(op.getName());
        if (op.getKind() == ASTConstants.FormalParamKind
                || op.getKind() == ASTConstants.BoundSymbolKind
                || op.getKind() == ASTConstants.ConstantDeclKind) {
            final Object bound = lexicalContext.lookup(op);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                return dynamicDomain(lazy.expr, lazy.con);
            }
            if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
                final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                        (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
                return dynamicDomain(substitution.expression, substitution.context);
            }
            if (bound instanceof OpDefNode) {
                if (((OpDefNode) bound).getInRecursive()) {
                final GpuCheckedRecursiveAnalysis.Summary summary = recursiveAnalysis.of(((OpDefNode) bound));
                if (!summary.primed.isEmpty()) return true;
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) bound), appl.getArgs(), summary, false))
                    if (dynamicDomain(dependency, lexicalContext)) return true;
                return false;
            }
            final OpDefNode def = nonRecursive((OpDefNode) bound);
                return dynamicDomain(def.getBody(),
                        tool.getOpContext(def, appl.getArgs(), lexicalContext, true));
            }
            if (bound == null) return op.getKind() != ASTConstants.ConstantDeclKind;
        }
        if (op.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(op)) {
            final Object bound = lexicalContext.lookup(op);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                return dynamicDomain(lazy.expr, lazy.con);
            }
            if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
                final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                        (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
                return dynamicDomain(substitution.expression, substitution.context);
            }
            if (((OpDefNode) op).getInRecursive()) {
                final GpuCheckedRecursiveAnalysis.Summary summary = recursiveAnalysis.of(((OpDefNode) op));
                if (!summary.primed.isEmpty()) return true;
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) op), appl.getArgs(), summary, false))
                    if (dynamicDomain(dependency, lexicalContext)) return true;
                return false;
            }
            final OpDefNode def = nonRecursive((OpDefNode) op);
            return dynamicDomain(def.getBody(), tool.getOpContext(def, appl.getArgs(), lexicalContext, true));
        }
        final tla2sany.semantic.ExprNode[] bounds = appl.getBdedQuantBounds();
        if (bounds != null) {
            for (tla2sany.semantic.ExprNode bound : bounds) {
                if (dynamicDomain(bound, lexicalContext)) return true;
            }
        }
        for (ExprOrOpArgNode arg : appl.getArgs()) if (dynamicDomain(arg, lexicalContext)) return true;
        return false;
    }

    private static List<BranchPlan> appendAtom(final List<BranchPlan> input, final SemanticNode node,
            final Context lexicalContext) {
        for (BranchPlan plan : input) plan.atoms.add(new Atom(node, lexicalContext));
        return input;
    }

    private static List<BranchPlan> copyPlans(final List<BranchPlan> source) {
        final List<BranchPlan> copy = new ArrayList<BranchPlan>(source.size());
        for (BranchPlan plan : source) copy.add(new BranchPlan(plan));
        return copy;
    }

    private void compileBranch(final BranchPlan plan) {
        final boolean[] boundNextVars = new boolean[vars.length];
        final List<Atom> bindings = new ArrayList<Atom>();
        final List<Atom> earlyPreFilters = new ArrayList<Atom>();
        final List<Atom> latePreFilters = new ArrayList<Atom>();
        final List<Atom> postFilters = new ArrayList<Atom>();
        final List<Guard> earlyPreGuards = new ArrayList<Guard>();
        final List<Guard> latePreGuards = new ArrayList<Guard>();
        final List<Guard> postGuards = new ArrayList<Guard>();
        for (Atom atom : plan.atoms) {
            if (compileBindingAtom(atom, boundNextVars, false)) {
                bindings.add(atom);
            } else if (requiresNextState(atom.node, atom.context)) {
                postFilters.add(atom);
            } else if (dependsOnDynamicBinding(atom.node, atom.context, plan.dynamicBindings)) {
                latePreFilters.add(atom);
            } else {
                earlyPreFilters.add(atom);
            }
        }
        for (Guard guard : plan.guards) {
            if (requiresNextState(guard.node, guard.context)) {
                postGuards.add(guard);
            } else if (dependsOnDynamicBinding(guard.node, guard.context, plan.dynamicBindings)) {
                latePreGuards.add(guard);
            } else {
                earlyPreGuards.add(guard);
            }
        }
        final List<Atom> generalUnchangedTargets = new ArrayList<Atom>();
        for (Atom target : plan.unchangedTargets) {
            final boolean[] before = boundNextVars.clone();
            if (!markUnchanged(target.node, target.context, boundNextVars)) {
                System.arraycopy(before, 0, boundNextVars, 0, boundNextVars.length);
                generalUnchangedTargets.add(target);
            }
        }
        for (Atom filter : earlyPreFilters) addFilter(filter.node, filter.context);
        for (Guard guard : earlyPreGuards) addGuard(guard);
        // A guarded dynamic domain must use the sequential cursor.  The ordinary
        // Cartesian fast path pre-evaluates every enum before it applies filters,
        // which is invalid when an inactive branch has a non-enumerable domain.
        final boolean sequentialEnumeration = !plan.dynamicBindings.isEmpty()
                && (!earlyPreFilters.isEmpty() || !earlyPreGuards.isEmpty());
        for (DynamicBinding dynamic : plan.dynamicBindings) {
            final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compile(tool, dynamic.context, vars, dynamic.bound, builder.locals());
            final int exprIndex = builder.addExpr(expr);
            if (DEBUG) System.out.println("GPU generic emit ENUM_LOCAL binding=" + dynamic.bindingKey
                    + " identity=" + System.identityHashCode(dynamic.bindingKey));
            builder.addOp(dynamic.nested || sequentialEnumeration ? GpuCheckedTlaSuccessorIR.OP_ENUM_LOCAL_NESTED
                    : GpuCheckedTlaSuccessorIR.OP_ENUM_LOCAL,
                    builder.locals().slot(dynamic.bindingKey), exprIndex);
            if (dynamic.tupleFormals != null) {
                final GpuCheckedTlaIR bind = GpuCheckedTlaIRCompiler.compileTupleBinding(vars, builder.locals(),
                        dynamic.bindingKey, dynamic.tupleFormals);
                builder.addOp(GpuCheckedTlaSuccessorIR.OP_FILTER, -1, builder.addExpr(bind));
            }
        }
        for (Atom filter : latePreFilters) addFilter(filter.node, filter.context);
        for (Guard guard : latePreGuards) addGuard(guard);
        for (RelationPredicate predicate : plan.relationPredicates) {
            builder.addOp(GpuCheckedTlaSuccessorIR.OP_RELATION_EXISTS, predicate.relation,
                    predicate.expected ? 1 : 0);
        }
        final List<PendingBinding> pendingBindings = new ArrayList<PendingBinding>();
        for (Atom binding : bindings) {
            final boolean[] targets = new boolean[vars.length];
            if (!compileBindingAtom(binding, targets, false)) {
                throw new IllegalStateException("GPU successor binding classification drifted: " + binding.node);
            }
            final boolean[] dependencies = new boolean[vars.length];
            final SemanticNode dependencyExpr = bindingDependencyExpression(binding.node, binding.context);
            if (dependencyExpr != null) {
                collectNextStateDependencies(dependencyExpr, binding.context, dependencies);
            }
            pendingBindings.add(PendingBinding.explicit(binding, targets, dependencies));
        }
        for (int i = 0; i < boundNextVars.length; i++) {
            if (boundNextVars[i]) continue;
            final Atom domain = actionDomain(i);
            if (domain == null) {
                throw unsupported("action branch leaves next-state variable " + varNames[i]
                        + " without a finite generator; bind it explicitly or define "
                        + ACTION_DOMAIN_PREFIX + varNames[i] + " as a finite candidate set");
            }
            final boolean[] dependencies = new boolean[vars.length];
            collectNextStateDependencies(domain.node, domain.context, dependencies);
            pendingBindings.add(PendingBinding.domain(i, domain, dependencies));
            boundNextVars[i] = true;
        }
        emitPendingBindings(pendingBindings);
        for (Atom filter : postFilters) addFilter(filter.node, filter.context);
        for (Guard guard : postGuards) addGuard(guard);
        for (Atom target : generalUnchangedTargets) addUnchangedFilter(target, false);
        for (Atom target : plan.changedTargets) {
            addUnchangedFilter(target, true);
        }
        for (int i = 0; i < boundNextVars.length; i++) {
            if (!boundNextVars[i]) {
                throw unsupported("action branch leaves next-state variable unconstrained: " + varNames[i]);
            }
        }
    }

    private void emitPendingBindings(final List<PendingBinding> pendingBindings) {
        final boolean[] emittedNextVars = new boolean[vars.length];
        int remaining = pendingBindings.size();
        while (remaining > 0) {
            boolean progressed = false;
            for (PendingBinding pending : pendingBindings) {
                if (pending.emitted || !dependenciesSatisfied(pending.dependencies, emittedNextVars)) continue;
                if (pending.explicit != null) {
                    if (!compileBindingAtom(pending.explicit, emittedNextVars, true)) {
                        throw new IllegalStateException("GPU successor binding emission drifted: "
                                + pending.explicit.node);
                    }
                } else {
                    final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compile(tool, pending.domain.context, vars,
                            pending.domain.node, builder.locals());
                    builder.addOp(hasAny(pending.dependencies)
                            ? GpuCheckedTlaSuccessorIR.OP_ENUM_NESTED : GpuCheckedTlaSuccessorIR.OP_ENUM,
                            pending.domainVariable, builder.addExpr(expr));
                    emittedNextVars[pending.domainVariable] = true;
                }
                pending.emitted = true;
                remaining--;
                progressed = true;
            }
            if (!progressed) {
                final StringBuilder blocked = new StringBuilder();
                for (PendingBinding pending : pendingBindings) {
                    if (pending.emitted) continue;
                    if (blocked.length() > 0) blocked.append(", ");
                    blocked.append(pending.description(varNames));
                }
                throw unsupported("cyclic or unresolved primed-variable dependency among finite next-state "
                        + "generators: " + blocked);
            }
        }
    }

    private static boolean dependenciesSatisfied(final boolean[] dependencies, final boolean[] emitted) {
        for (int i = 0; i < dependencies.length; i++) {
            if (dependencies[i] && !emitted[i]) return false;
        }
        return true;
    }

    private static boolean hasAny(final boolean[] values) {
        for (boolean value : values) if (value) return true;
        return false;
    }

    private SemanticNode bindingDependencyExpression(final SemanticNode node, final Context lexicalContext) {
        if (node == null || node.getKind() != ASTConstants.OpApplKind) return null;
        final OpApplNode appl = (OpApplNode) node;
        final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
        final ExprOrOpArgNode[] args = appl.getArgs();
        if ((opcode != OPCODE_eq && opcode != OPCODE_in) || args.length != 2) return null;
        if (primeVariableIndex(args[0], lexicalContext) != null) return args[1];
        if (opcode == OPCODE_eq && primeVariableIndex(args[1], lexicalContext) != null) return args[0];
        return null;
    }

    private void collectNextStateDependencies(final SemanticNode node, final Context lexicalContext,
            final boolean[] dependencies) {
        if (node == null) return;
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            collectNextStateDependencies(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), dependencies);
            return;
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            collectNextStateDependencies(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), dependencies);
            return;
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            collectNextStateDependencies(((LetInNode) node).getBody(), lexicalContext, dependencies);
            return;
        }
        if (node.getKind() != ASTConstants.OpApplKind) return;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode operator = appl.getOperator();
        {
            final Object bound = lexicalContext.lookup(operator);
            if (bound instanceof LazyValue) {
                final LazyValue lazy = (LazyValue) bound;
                collectNextStateDependencies(lazy.expr, lazy.con, dependencies);
                return;
            }
            if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
                final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                        (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
                collectNextStateDependencies(substitution.expression, substitution.context, dependencies);
                return;
            }
        }
        if (BuiltInOPs.getOpCode(operator.getName()) == OPCODE_prime) {
            final Integer dependency = primeVariableIndex(appl, lexicalContext);
            if (dependency == null) {
                throw unsupported("prime dependency is not a state variable: " + node);
            }
            dependencies[dependency.intValue()] = true;
            return;
        }
        if (operator.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(operator)) {
            if (((OpDefNode) operator).getInRecursive()) {
                final GpuCheckedRecursiveAnalysis.Summary summary = recursiveAnalysis.of(((OpDefNode) operator));
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) operator), appl.getArgs(), summary, false))
                    collectNextStateDependencies(dependency, lexicalContext, dependencies);
                if (!summary.primed.isEmpty()) throw unsupported("primed recursive formals require dependency substitution support");
                return;
            }
            final OpDefNode def = nonRecursive((OpDefNode) operator);
            collectNextStateDependencies(def.getBody(),
                    tool.getOpContext(def, appl.getArgs(), lexicalContext, true), dependencies);
            return;
        }
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            collectNextStateDependencies(arg, lexicalContext, dependencies);
        }
        if (appl.getBdedQuantBounds() != null) {
            for (SemanticNode bound : appl.getBdedQuantBounds())
                collectNextStateDependencies(bound, lexicalContext, dependencies);
        }
    }

    private boolean compileBindingAtom(final Atom atom, final boolean[] boundNextVars) {
        return compileBindingAtom(atom, boundNextVars, true);
    }

    private boolean compileBindingAtom(final Atom atom, final boolean[] boundNextVars, final boolean emit) {
        final SemanticNode node = atom.node;
        final Context lexicalContext = atom.context;
        if (node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final int opcode = BuiltInOPs.getOpCode(appl.getOperator().getName());
        final ExprOrOpArgNode[] args = appl.getArgs();
        if ((opcode == OPCODE_eq || opcode == OPCODE_in) && args.length == 2) {
            Integer primeVar = primeVariableIndex(args[0], lexicalContext);
            SemanticNode valueOrDomain = args[1];
            if (primeVar == null && opcode == OPCODE_eq) {
                primeVar = primeVariableIndex(args[1], lexicalContext);
                valueOrDomain = args[0];
            }
            if (primeVar != null) {
                final int index = primeVar.intValue();
                if (boundNextVars[index]) return false;
                if (emit) {
                    final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compile(tool, lexicalContext, vars,
                            valueOrDomain, builder.locals());
                    final int exprIndex = builder.addExpr(expr);
                    if (DEBUG) {
                        System.out.println("GPU generic emit " + (opcode == OPCODE_eq ? "ASSIGN" : "ENUM")
                                + " var=" + index + " expr=" + exprIndex + " node=" + node);
                    }
                    final int successorOp;
                    if (opcode == OPCODE_eq) successorOp = GpuCheckedTlaSuccessorIR.OP_ASSIGN;
                    else successorOp = requiresNextState(valueOrDomain, lexicalContext)
                            ? GpuCheckedTlaSuccessorIR.OP_ENUM_NESTED : GpuCheckedTlaSuccessorIR.OP_ENUM;
                    builder.addOp(successorOp, index, exprIndex);
                }
                boundNextVars[index] = true;
                return true;
            }
        }
        if (opcode == OPCODE_unchanged && args.length == 1) {
            return markUnchanged(args[0], lexicalContext, boundNextVars);
        }
        return false;
    }

    private Atom actionDomain(final int variable) {
        final OpDefNode def = tool.getSpecProcessor().getRootModule().getOpDef(
                ACTION_DOMAIN_PREFIX + varNames[variable]);
        if (def == null) return null;
        if (def.getParams().length != 0) {
            throw unsupported("finite action domain " + def.getName() + " must have arity zero");
        }
        return new Atom(def.getBody(), Context.Empty);
    }

    private boolean markUnchanged(final SemanticNode node, final Context lexicalContext,
            final boolean[] boundNextVars) {
        if (node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return markUnchanged(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), boundNextVars);
        }
        if (node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return markUnchanged(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()), boundNextVars);
        }
        if (node.getKind() == ASTConstants.LetInKind) {
            return markUnchanged(((LetInNode) node).getBody(), lexicalContext, boundNextVars);
        }
        if (node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode operator = appl.getOperator();
        if (operator.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(operator)) {
            final OpDefNode def = nonRecursive((OpDefNode) operator);
            return markUnchanged(def.getBody(), tool.getOpContext(def, appl.getArgs(), lexicalContext, true),
                    boundNextVars);
        }
        if (appl.getOperator().getKind() == ASTConstants.VariableDeclKind && appl.getArgs().length == 0) {
            final Integer index = varIndex.get(appl.getOperator().getName());
            if (index == null) throw unsupported("unknown UNCHANGED variable: " + appl.getOperator().getName());
            if (boundNextVars[index.intValue()]) return false;
            boundNextVars[index.intValue()] = true;
            return true;
        }
        if (BuiltInOPs.getOpCode(appl.getOperator().getName()) != OPCODE_tup) return false;
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            if (!markUnchanged(arg, lexicalContext, boundNextVars)) return false;
        }
        return true;
    }

    private void addFilter(final SemanticNode predicate, final Context lexicalContext) {
        final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compile(tool, lexicalContext, vars, predicate, builder.locals());
        final int exprIndex = builder.addExpr(expr);
        if (DEBUG) {
            System.out.println("GPU generic emit FILTER expr=" + exprIndex + " node=" + predicate);
        }
        builder.addOp(GpuCheckedTlaSuccessorIR.OP_FILTER, -1, exprIndex);
    }

    private void addGuard(final Guard guard) {
        final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compilePredicate(tool, guard.context, vars,
                guard.node, builder.locals(), !guard.expected);
        final int exprIndex = builder.addExpr(expr);
        if (DEBUG) {
            System.out.println("GPU generic emit FILTER guard=" + guard.expected
                    + " expr=" + exprIndex + " node=" + guard.node);
        }
        builder.addOp(GpuCheckedTlaSuccessorIR.OP_FILTER, -1, exprIndex);
    }

    private void addUnchangedFilter(final Atom target, final boolean negate) {
        final GpuCheckedTlaIR expr = GpuCheckedTlaIRCompiler.compileUnchanged(tool, target.context, vars, target.node,
                builder.locals(), negate);
        final int exprIndex = builder.addExpr(expr);
        if (DEBUG) {
            System.out.println("GPU generic emit FILTER " + (negate ? "changed" : "unchanged")
                    + " expr=" + exprIndex + " node=" + target.node);
        }
        builder.addOp(GpuCheckedTlaSuccessorIR.OP_FILTER, -1, exprIndex);
    }

    private boolean requiresNextState(final SemanticNode node, final Context lexicalContext) {
        if (node != null && node.getKind() == ASTConstants.SubstInKind) {
            final SubstInNode substitution = (SubstInNode) node;
            return requiresNextState(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node != null && node.getKind() == ASTConstants.APSubstInKind) {
            final APSubstInNode substitution = (APSubstInNode) node;
            return requiresNextState(substitution.getBody(),
                    GpuCheckedTlaIRCompiler.withSubstitutions(lexicalContext, substitution.getSubsts()));
        }
        if (node != null && node.getKind() == ASTConstants.LetInKind) {
            return requiresNextState(((LetInNode) node).getBody(), lexicalContext);
        }
        if (node == null || node.getKind() != ASTConstants.OpApplKind) return false;
        final OpApplNode appl = (OpApplNode) node;
        final SymbolNode op = appl.getOperator();
        // TLC binds expression actuals lazily in their caller's lexical context.
        // A formal's zero-argument syntax does not imply a state-level value:
        // its actual may read a primed variable and must remain a post-filter.
        final Object bound = lexicalContext.lookup(op);
        if (bound instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) bound;
            return requiresNextState(lazy.expr, lazy.con);
        }
        if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
            final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                    (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
            return requiresNextState(substitution.expression, substitution.context);
        }
        final int opcode = BuiltInOPs.getOpCode(op.getName());
        if (opcode == OPCODE_prime || opcode == OPCODE_unchanged) return true;
        if (op.getKind() == ASTConstants.UserDefinedOpKind
                && !GpuCheckedTlaIRCompiler.isDirectOperator(op)) {
            if (((OpDefNode) op).getInRecursive()) {
                final GpuCheckedRecursiveAnalysis.Summary summary = recursiveAnalysis.of(((OpDefNode) op));
                if (!summary.primed.isEmpty()) return true;
                for (SemanticNode dependency : GpuCheckedRecursiveAnalysis.dependencies(((OpDefNode) op), appl.getArgs(), summary, false))
                    if (requiresNextState(dependency, lexicalContext)) return true;
                return false;
            }
            final OpDefNode def = nonRecursive((OpDefNode) op);
            return requiresNextState(def.getBody(), tool.getOpContext(def, appl.getArgs(), lexicalContext, true));
        }
        for (ExprOrOpArgNode arg : appl.getArgs()) {
            if (requiresNextState(arg, lexicalContext)) return true;
        }
        if (appl.getBdedQuantBounds() != null) {
            for (SemanticNode domain : appl.getBdedQuantBounds())
                if (requiresNextState(domain, lexicalContext)) return true;
        }
        return false;
    }

    private OpDefNode substitutedOperator(final SymbolNode symbol, final Context lexicalContext) {
        Object value = tool.lookup(symbol,
                GpuCheckedTlaIRCompiler.evaluationContext(lexicalContext), false);
        while (value instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) value;
            if (!(lazy.expr instanceof OpArgNode)) return null;
            value = tool.lookup(((OpArgNode) lazy.expr).getOp(), lazy.con, false);
        }
        return value instanceof OpDefNode ? nonRecursive((OpDefNode) value) : null;
    }

    private Integer primeVariableIndex(final SemanticNode node, final Context lexicalContext) {
        if (node.getKind() != ASTConstants.OpApplKind) return null;
        final OpApplNode appl = (OpApplNode) node;
        final Object bound = lexicalContext.lookup(appl.getOperator());
        if (bound instanceof LazyValue) {
            final LazyValue lazy = (LazyValue) bound;
            return primeVariableIndex(lazy.expr, lazy.con);
        }
        if (bound instanceof GpuCheckedTlaIRCompiler.GpuSubstitution) {
            final GpuCheckedTlaIRCompiler.GpuSubstitution substitution =
                    (GpuCheckedTlaIRCompiler.GpuSubstitution) bound;
            return primeVariableIndex(substitution.expression, substitution.context);
        }
        if (BuiltInOPs.getOpCode(appl.getOperator().getName()) != OPCODE_prime) return null;
        final ExprOrOpArgNode[] args = appl.getArgs();
        if (args.length != 1 || args[0].getKind() != ASTConstants.OpApplKind) return null;
        final OpApplNode var = (OpApplNode) args[0];
        if (var.getOperator().getKind() != ASTConstants.VariableDeclKind) return null;
        final Integer index = varIndex.get(var.getOperator().getName());
        if (index == null) throw unsupported("unknown primed variable: " + var.getOperator().getName());
        return index;
    }

    private static final class Atom {
        private final SemanticNode node;
        private final Context context;

        private Atom(final SemanticNode node, final Context context) {
            this.node = node;
            this.context = context;
        }
    }

    private static final class Guard {
        private final SemanticNode node;
        private final Context context;
        private final boolean expected;

        private Guard(final SemanticNode node, final Context context, final boolean expected) {
            this.node = node;
            this.context = context;
            this.expected = expected;
        }
    }

    private static final class DynamicBinding {
        private final Object bindingKey;
        private final FormalParamNode[] tupleFormals;
        private final SemanticNode bound;
        private final Context context;
        private final boolean nested;

        private DynamicBinding(final FormalParamNode formal, final SemanticNode bound, final Context context,
                final boolean nested) {
            this.bindingKey = formal;
            this.tupleFormals = null;
            this.bound = bound;
            this.context = context;
            this.nested = nested;
        }

        private DynamicBinding(final FormalParamNode[] formals, final SemanticNode bound, final Context context,
                final boolean nested) {
            this.bindingKey = new Object();
            this.tupleFormals = formals.clone();
            this.bound = bound;
            this.context = context;
            this.nested = nested;
        }
    }

    private static final class RelationPredicate {
        private final int relation;
        private final boolean expected;

        private RelationPredicate(final int relation, final boolean expected) {
            this.relation = relation;
            this.expected = expected;
        }
    }

    private static final class PendingBinding {
        private final Atom explicit;
        private final Integer domainVariable;
        private final Atom domain;
        private final boolean[] targets;
        private final boolean[] dependencies;
        private boolean emitted;

        private PendingBinding(final Atom explicit, final Integer domainVariable, final Atom domain,
                final boolean[] targets, final boolean[] dependencies) {
            this.explicit = explicit;
            this.domainVariable = domainVariable;
            this.domain = domain;
            this.targets = targets;
            this.dependencies = dependencies;
        }

        private static PendingBinding explicit(final Atom atom, final boolean[] targets,
                final boolean[] dependencies) {
            return new PendingBinding(atom, null, null, targets, dependencies);
        }

        private static PendingBinding domain(final int variable, final Atom domain,
                final boolean[] dependencies) {
            final boolean[] targets = new boolean[dependencies.length];
            targets[variable] = true;
            return new PendingBinding(null, Integer.valueOf(variable), domain, targets, dependencies);
        }

        private String description(final String[] variableNames) {
            final StringBuilder text = new StringBuilder();
            for (int i = 0; i < targets.length; i++) {
                if (!targets[i]) continue;
                if (text.length() > 0) text.append('+');
                text.append(variableNames[i]).append('\'');
            }
            text.append(" depends on ");
            boolean first = true;
            for (int i = 0; i < dependencies.length; i++) {
                if (!dependencies[i]) continue;
                if (!first) text.append('+');
                text.append(variableNames[i]).append('\'');
                first = false;
            }
            if (first) text.append("<none>");
            return text.toString();
        }
    }

    private static final class BranchPlan {
        private final List<Atom> atoms;
        private final List<Guard> guards;
        private final List<DynamicBinding> dynamicBindings;
        private final List<Atom> unchangedTargets;
        private final List<Atom> changedTargets;
        private final List<RelationPredicate> relationPredicates;

        private BranchPlan() {
            this.atoms = new ArrayList<Atom>();
            this.guards = new ArrayList<Guard>();
            this.dynamicBindings = new ArrayList<DynamicBinding>();
            this.unchangedTargets = new ArrayList<Atom>();
            this.changedTargets = new ArrayList<Atom>();
            this.relationPredicates = new ArrayList<RelationPredicate>();
        }

        private BranchPlan(final BranchPlan source) {
            this.atoms = new ArrayList<Atom>(source.atoms);
            this.guards = new ArrayList<Guard>(source.guards);
            this.dynamicBindings = new ArrayList<DynamicBinding>(source.dynamicBindings);
            this.unchangedTargets = new ArrayList<Atom>(source.unchangedTargets);
            this.changedTargets = new ArrayList<Atom>(source.changedTargets);
            this.relationPredicates = new ArrayList<RelationPredicate>(source.relationPredicates);
        }
    }

    private static OpDefNode nonRecursive(final OpDefNode definition) {
        if (definition.getInRecursive()) {
            throw unsupported("recursive operator requires GPU call-frame support: "
                    + definition.getName() + " at " + definition.getLocation());
        }
        return definition;
    }

    private static UnsupportedOperationException unsupported(final String message) {
        return new UnsupportedOperationException("GPU TLA+ successor compiler: " + message);
    }
}
