package tlc2.tool.gpu;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

import tla2sany.semantic.*;
import tlc2.tool.BuiltInOPs;
import tlc2.tool.ToolGlobals;

/** Finite, monotone summaries of value-operator call cycles. Compile time only. */
final class GpuCheckedRecursiveAnalysis implements ToolGlobals {
    static final class Summary {
        final Set<SymbolNode> reads = symbols();
        final Set<SymbolNode> primed = symbols();
        boolean composition;
        boolean merge(Summary other) {
            boolean changed = reads.addAll(other.reads);
            changed |= primed.addAll(other.primed);
            if (other.composition && !composition) { composition = true; changed = true; }
            return changed;
        }
    }
    private final IdentityHashMap<OpDefNode, Summary> functions = new IdentityHashMap<OpDefNode, Summary>();
    private static Set<SymbolNode> symbols() {
        return Collections.newSetFromMap(new IdentityHashMap<SymbolNode, Boolean>());
    }
    Summary of(OpDefNode definition) {
        discover(definition, Collections.newSetFromMap(new IdentityHashMap<SemanticNode, Boolean>()));
        boolean changed;
        do {
            changed = false;
            for (OpDefNode function : new ArrayList<OpDefNode>(functions.keySet()))
                changed |= functions.get(function).merge(expression(function.getBody()));
        } while (changed);
        return functions.get(definition);
    }
    private void discover(SemanticNode node, Set<SemanticNode> seen) {
        if (node == null || !seen.add(node)) return;
        if (node instanceof OpDefNode) {
            OpDefNode def = (OpDefNode) node;
            if (!functions.containsKey(def)) functions.put(def, new Summary());
            discover(def.getBody(), seen);
        } else if (node instanceof OpApplNode) {
            OpApplNode appl = (OpApplNode) node;
            if (appl.getOperator() instanceof OpDefNode && appl.getOperator().getKind() == ASTConstants.UserDefinedOpKind && !GpuCheckedTlaIRCompiler.isDirectOperator(appl.getOperator()))
                discover(appl.getOperator(), seen);
            for (ExprOrOpArgNode arg : appl.getArgs()) discover(arg, seen);
            if (appl.getBdedQuantBounds() != null) for (ExprNode bound : appl.getBdedQuantBounds()) discover(bound, seen);
        } else if (node instanceof LetInNode) {
            discover(((LetInNode) node).getBody(), seen);
            for (OpDefNode def : ((LetInNode) node).getLets()) discover(def, seen);
        } else if (node instanceof SubstInNode) {
            discover(((SubstInNode) node).getBody(), seen);
            for (Subst subst : ((SubstInNode) node).getSubsts()) discover(subst.getExpr(), seen);
        } else if (node instanceof APSubstInNode) {
            discover(((APSubstInNode) node).getBody(), seen);
            for (Subst subst : ((APSubstInNode) node).getSubsts()) discover(subst.getExpr(), seen);
        }
    }
    private Summary expression(SemanticNode node) {
        Summary result = new Summary();
        if (node instanceof OpApplNode) {
            OpApplNode appl = (OpApplNode) node;
            SymbolNode op = appl.getOperator();
            ExprOrOpArgNode[] args = appl.getArgs();
            int opcode = BuiltInOPs.getOpCode(op.getName());
            Summary callee = functions.get(op);
            if (callee != null) {
                FormalParamNode[] formals = ((OpDefNode) op).getParams();
                for (SymbolNode symbol : callee.reads) {
                    int param = index(formals, symbol);
                    if (param < 0) result.reads.add(symbol);
                    else result.merge(expression(args[param]));
                }
                for (SymbolNode symbol : callee.primed) {
                    int param = index(formals, symbol);
                    if (param < 0) result.primed.add(symbol);
                    else { Summary actual = expression(args[param]); result.primed.addAll(actual.reads); result.primed.addAll(actual.primed); }
                }
                result.composition = callee.composition;
            } else {
                if (op.getKind() == ASTConstants.VariableDeclKind || op.getKind() == ASTConstants.FormalParamKind
                        || op.getKind() == ASTConstants.BoundSymbolKind || op.getKind() == ASTConstants.ConstantDeclKind)
                    result.reads.add(op);
                for (ExprOrOpArgNode arg : args) result.merge(expression(arg));
                if (opcode == OPCODE_prime || opcode == OPCODE_unchanged) {
                    result.primed.addAll(result.reads); result.reads.clear();
                }
                result.composition |= opcode == OPCODE_cdot;
            }
            if (appl.getBdedQuantBounds() != null) {
                // Bound formals are local to the operator body, not caller dependencies.
                if (appl.getBdedQuantSymbolLists() != null) for (FormalParamNode[] row : appl.getBdedQuantSymbolLists())
                    for (FormalParamNode formal : row) { result.reads.remove(formal); result.primed.remove(formal); }
                for (ExprNode bound : appl.getBdedQuantBounds()) result.merge(expression(bound));
            }
        } else if (node instanceof LetInNode) result.merge(expression(((LetInNode) node).getBody()));
        else if (node instanceof SubstInNode) {
            SubstInNode subst = (SubstInNode) node;
            result.merge(expression(subst.getBody())); substitute(result, subst.getSubsts());
        } else if (node instanceof APSubstInNode) {
            APSubstInNode subst = (APSubstInNode) node;
            result.merge(expression(subst.getBody())); substitute(result, subst.getSubsts());
        }
        return result;
    }
    private void substitute(Summary summary, Subst[] bindings) {
        for (Subst binding : bindings) {
            boolean read = summary.reads.remove(binding.getOp()), prime = summary.primed.remove(binding.getOp());
            if (read || prime) {
                Summary replacement = expression(binding.getExpr());
                if (read) summary.merge(replacement);
                if (prime) { summary.primed.addAll(replacement.reads); summary.primed.addAll(replacement.primed); }
            }
        }
    }
    private static int index(FormalParamNode[] formals, SymbolNode symbol) {
        for (int i = 0; i < formals.length; i++) if (formals[i] == symbol) return i;
        return -1;
    }
    static List<SemanticNode> dependencies(OpDefNode definition, ExprOrOpArgNode[] args, Summary summary, boolean prime) {
        List<SemanticNode> result = new ArrayList<SemanticNode>();
        for (SymbolNode symbol : prime ? summary.primed : summary.reads) {
            int param = index(definition.getParams(), symbol);
            result.add(param < 0 ? new OpApplNode(symbol) : args[param]);
        }
        return result;
    }
}
