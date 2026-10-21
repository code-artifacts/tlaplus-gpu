package tlc2.tool.gpu;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

import tla2sany.semantic.ModuleNode;
import tla2sany.semantic.OpDefNode;
import tla2sany.semantic.SymbolNode;
import tlc2.tool.ITool;
import tlc2.util.Context;

/** Conservative proof for model-specific kernels, using the parsed syntax. */
final class GpuCheckedSemanticSpecializations {
    private static final String[][] KVSNAP_MODULES = {
        { "KVsnap", "0073c99051c09b528ee266e0c18e0a5741feb9f9ab307820e0bb33a5025be6fe" },
        { "ClientCentric", "9391e6ef64dabfff9b2c32ed9a4680f8609ab9ad2194cd30d74659440f61ce0d" },
        { "Util", "6ad396bc50c381ef6ce0c17e939049b0e05aa5b28582d7236833b56ba6d64612" },
        { "Functions", "752b25ff4439592dcb3b0dcdc045bcdca88d13935911c5e42d9598217fa859f2" },
        { "Folds", "bea14e74fb46ae1e61dc159356524e528067ff2e627bd1de37ff8f5d71578f48" }
    };

    private GpuCheckedSemanticSpecializations() { }

    static boolean isSetToSeq(final ITool tool, final SymbolNode symbol,
            final Context context) {
        if (!(symbol instanceof OpDefNode)
                || tool.lookup(symbol, context, false) != symbol
                || hasOverrides(tool)) return false;
        final OpDefNode definition = ((OpDefNode) symbol).getSource();
        return definition.getParams().length == 1
                && definition.getBody().getTreeNode() != null
                && "CHOOSEf\\in[1..Cardinality(S)->S]:IsInjective(f)".equals(
                    definition.getBody().getTreeNode().getHumanReadableImage())
                && "KVsnap".equals(definition.getLocation().source())
                && trustedKvsnapFailure(tool) == null;
    }

    static String trustedKvsnapFailure(final ITool tool) {
        if (hasOverrides(tool)) return "model-specific GPU kernels do not accept operator overrides";
        final ModuleNode[] modules = tool.getSpecProcessor().getModuleTbl().getModuleNodes();
        for (String[] expected : KVSNAP_MODULES) {
            ModuleNode found = null;
            for (ModuleNode module : modules) {
                if (expected[0].equals(module.getName().toString())) found = module;
            }
            if (found == null || found.getTreeNode() == null) {
                return "specialization requires parsed module " + expected[0];
            }
            if (!expected[1].equals(syntaxDigest(found))) {
                return "parsed definition of " + expected[0] + " differs from the GPU specialization";
            }
        }
        return null;
    }

    private static boolean hasOverrides(final ITool tool) {
        return !tool.getModelConfig().getOverrides().isEmpty()
                || !tool.getModelConfig().getModOverrides().isEmpty();
    }

    private static String syntaxDigest(final ModuleNode module) {
        try {
            // SANY supplies syntax tokens without comments or layout whitespace.
            // String-literal contents retain their original whitespace.
            final byte[] digest = MessageDigest.getInstance("SHA-256").digest(
                    module.getTreeNode().getHumanReadableImage().getBytes(StandardCharsets.UTF_8));
            final StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte value : digest) {
                hex.append(Character.forDigit((value >>> 4) & 15, 16));
                hex.append(Character.forDigit(value & 15, 16));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException failure) {
            throw new IllegalStateException("SHA-256 unavailable", failure);
        }
    }
}
