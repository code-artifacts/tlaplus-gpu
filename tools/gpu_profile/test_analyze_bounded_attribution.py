"""Guard against attributing a shared recursive helper to its missing caller."""
from pathlib import Path
import tempfile
import unittest

from analyze_bounded_attribution import context, disassembly_map


class AttributionTests(unittest.TestCase):
    def test_shared_helper_is_not_identity_without_retained_caller(self):
        self.assertEqual(context((('GPUCheckedTla.cu', 1639),
            ('GPUCheckedTla.cu', 1647), ('GPUCheckedTla.cu', 2030))),
            'shared_semantic_helper_caller_not_retained')

    def test_explicit_pair_caller_is_identity(self):
        self.assertEqual(context((('GPUCheckedTla.cu', 1639),
            ('GPUCheckedTla.cu', 1856), ('GPUCheckedTla.cu', 2230))),
            'explicit_identity_inline_origin')

    def test_ir_origin_does_not_claim_next_rather_than_checks(self):
        self.assertEqual(context((('GPUCheckedTlaEvalBody.cuh', 711),)),
            'explicit_ir_inline_origin_not_separated_by_next_vs_checks')

    def test_instruction_mapping_resets_and_retains_inline_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.sass'
            path.write_text('//## File "GPUCheckedTla.cu", line 1639 inlined at "GPUCheckedTla.cu", line 2230\n'
                '//## File "GPUCheckedTla.cu", line 2230\n'
                ' /*0008*/ MOV R1, R2;\n'
                ' /*0010*/ IADD R1, R2, 1;\n'
                '//## File "GPUCheckedTlaEvalBody.cuh", line 711\n'
                ' /*0018*/ MOV R1, R3;\n')
            result = disassembly_map(path, {8, 16, 24})
            self.assertEqual(result[8], result[16])
            self.assertEqual(len(result[24]), 1)
            self.assertEqual(context(result[24]),
                'explicit_ir_inline_origin_not_separated_by_next_vs_checks')


if __name__ == '__main__':
    unittest.main()
