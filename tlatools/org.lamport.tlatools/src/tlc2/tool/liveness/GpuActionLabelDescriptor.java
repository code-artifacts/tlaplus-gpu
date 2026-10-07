package tlc2.tool.liveness;

import tla2sany.semantic.ExprNode;
import tlc2.util.Context;

/**
 * A conservative description of liveness action predicates that an optional
 * compiled backend can evaluate without traversing TLC's liveness AST.
 */
public final class GpuActionLabelDescriptor {
    public enum Kind {
        DIRECT,
        NEGATED,
        WEAK_FAIR
    }

    private final Kind kind;
    private final ExprNode body;
    private final ExprNode subscript;
    private final Context context;
    private final boolean boxAction;

    private GpuActionLabelDescriptor(final Kind kind, final LNAction action) {
        this.kind = kind;
        this.body = action.getBody();
        this.subscript = action.getSubscript();
        this.context = action.getContext();
        this.boxAction = action.isBoxAction();
    }

    public static GpuActionLabelDescriptor classify(final LiveExprNode label) {
        if (label instanceof LNAction) {
            return new GpuActionLabelDescriptor(Kind.DIRECT,
                    (LNAction) label);
        }
        if (label instanceof LNNeg
                && ((LNNeg) label).getBody() instanceof LNAction) {
            return new GpuActionLabelDescriptor(Kind.NEGATED,
                    (LNAction) ((LNNeg) label).getBody());
        }
        if (!(label instanceof LNDisj)
                || ((LNDisj) label).getCount() != 2) {
            return null;
        }
        final LiveExprNode left = ((LNDisj) label).getBody(0);
        final LiveExprNode right = ((LNDisj) label).getBody(1);
        final LNStateEnabled enabled = weakFairEnabled(left, right);
        final LNAction action = weakFairAction(left, right);
        if (enabled == null || action == null
                || enabled.getPredicate() != action.getBody()
                || enabled.getSubscript() != action.getSubscript()
                || enabled.getContext() != action.getContext()
                || enabled.isBoxAction() != action.isBoxAction()) {
            return null;
        }
        return new GpuActionLabelDescriptor(Kind.WEAK_FAIR, action);
    }

    private static LNStateEnabled weakFairEnabled(final LiveExprNode left,
            final LiveExprNode right) {
        final LiveExprNode candidate = left instanceof LNNeg ? left : right;
        return candidate instanceof LNNeg
                && ((LNNeg) candidate).getBody() instanceof LNStateEnabled
                        ? (LNStateEnabled) ((LNNeg) candidate).getBody() : null;
    }

    private static LNAction weakFairAction(final LiveExprNode left,
            final LiveExprNode right) {
        if (left instanceof LNAction) return (LNAction) left;
        return right instanceof LNAction ? (LNAction) right : null;
    }

    public Kind kind() {
        return kind;
    }

    public ExprNode body() {
        return body;
    }

    public ExprNode subscript() {
        return subscript;
    }

    public Context context() {
        return context;
    }

    public boolean isBoxAction() {
        return boxAction;
    }
}
