package tlc2.tool.liveness;

import tla2sany.semantic.ExprNode;
import tlc2.util.Context;

/**
 * Conservative, compiler-facing description of a liveness state predicate.
 * It keeps package-private liveness nodes out of the GPU package while still
 * allowing checked-auto to lower predicates without evaluating TLC states on
 * the host.
 */
public final class GpuStateLabelDescriptor {
	public enum Kind {
		EXPRESSION,
		ENABLED,
		CONSTANT
	}

	private final Kind kind;
	private final ExprNode body;
	private final ExprNode subscript;
	private final Context context;
	private final boolean boxAction;
	private final boolean negate;
	private final boolean constant;

	private GpuStateLabelDescriptor(final Kind kind, final ExprNode body,
			final ExprNode subscript, final Context context,
			final boolean boxAction, final boolean negate,
			final boolean constant) {
		this.kind = kind;
		this.body = body;
		this.subscript = subscript;
		this.context = context;
		this.boxAction = boxAction;
		this.negate = negate;
		this.constant = constant;
	}

	public static GpuStateLabelDescriptor classify(final LiveExprNode label) {
		return classify(label, false);
	}

	private static GpuStateLabelDescriptor classify(final LiveExprNode label,
			final boolean negate) {
		if (label instanceof LNNeg) {
			return classify(((LNNeg) label).getBody(), !negate);
		}
		if (label instanceof LNBool) {
			return new GpuStateLabelDescriptor(Kind.CONSTANT, null, null,
					null, false, false,
					((LNBool) label).b ^ negate);
		}
		if (label instanceof LNStateAST) {
			final LNStateAST state = (LNStateAST) label;
			return new GpuStateLabelDescriptor(Kind.EXPRESSION,
					state.getBody(), null, state.getContext(), false,
					negate, false);
		}
		if (label instanceof LNStateEnabled) {
			final LNStateEnabled enabled = (LNStateEnabled) label;
			return new GpuStateLabelDescriptor(Kind.ENABLED,
					enabled.getPredicate(), enabled.getSubscript(),
					enabled.getContext(), enabled.isBoxAction(), negate,
					false);
		}
		return null;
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

	public boolean isNegated() {
		return negate;
	}

	public boolean constant() {
		return constant;
	}
}
