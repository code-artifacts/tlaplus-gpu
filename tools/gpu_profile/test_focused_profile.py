#!/usr/bin/env python3
"""Guard the isolated transform's safety-sensitive anchors and fixed launch policy."""
import unittest
import re
from prepare_focused_profile import SRC, CU, BODY, instrument, once


class TransformChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=(SRC/CU).read_text()
        cls.profile=instrument(cls.original)

    def test_reserved_publication_is_byte_identical(self):
        first='        if (id == 0) {\n            result = atomicAdd(dSemanticNextStableId, 1) + 1;'
        last='        } else if (id > 0) {'
        def region(text):
            start=text.index(first);return text[start:text.index(last,start)]
        self.assertEqual(region(self.original),region(self.profile))

    def test_launch_and_allocator_expressions_unchanged(self):
        for text in [
            'const int launchCapacity = gGenericHasCalls && gGenericBatchStates > 16384 ? 16384 : gGenericBatchStates;',
            'const int off = atomicAdd(heapTop, words);',
        ]:
            self.assertEqual(self.original.count(text),1)
            self.assertEqual(self.profile.count(text),1)
        original_line=next(x for x in self.original.splitlines() if 'off + words > heapWords' in x)
        self.assertIn(original_line,self.profile)

    def test_default_off_and_unique_dispatch(self):
        self.assertIn('#define TLC_FOCUSED_PROFILE 0',self.profile)
        self.assertEqual(self.profile.count('focused_profile::Source profileSource('),1)
        self.assertEqual(self.profile.count('profileVisit.observe(id);'),2)
        self.assertEqual((SRC/BODY).read_text().count('        const int op = (int) program[pc];'),1)
        self.assertNotIn('__syncthreads',self.profile.replace(self.original,''))

    def test_rejects_anchor_drift(self):
        with self.assertRaises(ValueError):once('two two','two','x')
        with self.assertRaises(ValueError):instrument(self.original.replace('    if (idx >= currentSize) return;','    if (idx >= currentSize) { return; }'))

    def test_compile_disabled_projection_preserves_original_tokens(self):
        source=self.profile
        start=source.index('\n#ifndef TLC_FOCUSED_PROFILE')
        end=source.index('\n#endif',source.index('#else',start))+len('\n#endif')
        source=source[:start]+source[end:]
        while 'FOCUSED(' in source:
            start=source.index('FOCUSED(');end=start+len('FOCUSED(');depth=1
            while depth:
                if source[end]=='(':depth+=1
                if source[end]==')':depth-=1
                end+=1
            source=source[:start]+source[end:]
        self.assertEqual(re.findall(r'\S+',self.original),re.findall(r'\S+',source))


if __name__=='__main__':unittest.main()
