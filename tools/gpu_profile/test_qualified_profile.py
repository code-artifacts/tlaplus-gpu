#!/usr/bin/env python3
"""Safety checks for the observation transform, not GPU algorithm tests."""
import re
import unittest
from qualify_focused_profile import SRC, CU, HERE, transform, device_header, load_tool


class QualificationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=(SRC/CU).read_text()
        cls.profile=transform(cls.original)
        cls.header=device_header()
        cls.old=load_tool('prepare_focused_profile')

    def test_original_publication_bytes_unchanged(self):
        start='        if (id == 0) {\n            result = atomicAdd(dSemanticNextStableId, 1) + 1;'
        end='        } else if (id > 0) {'
        def region(s):a=s.index(start);return s[a:s.index(end,a)]
        self.assertEqual(region(self.original),region(self.profile))

    def test_same_stream_copy_before_original_fence(self):
        start=self.profile.index('static bool gpuSegmentProcessInput(')
        section=self.profile[start:]
        copy=section.index('focused_profile::enqueue(gGpuComputeStream)')
        fence=section.index('cudaStreamSynchronize(gGpuComputeStream)')
        emit=section.index('focused_profile::emit(')
        self.assertLess(copy,fence);self.assertLess(fence,emit)
        self.assertIn('err == cudaSuccess && focused_profile::emit',section)

    def test_no_descriptor_allocation_or_blocking_copy(self):
        hot=self.header[self.header.index('inline cudaError_t reset('):]
        for forbidden in ['cudaMalloc(', 'cudaHostAlloc(', 'cudaMemcpy(',
                          'cudaMemcpyFromSymbol(', 'cudaStreamSynchronize(',
                          'cudaDeviceSynchronize(', '__syncthreads(']:
            self.assertNotIn(forbidden,hot)
        self.assertIn('cudaMemcpyAsync(host.pinned, host.device,',hot)
        self.assertIn('cudaMemcpyDeviceToHost, stream',hot)

    def test_off_and_count_mode_are_separate(self):
        self.assertIn('if (!input || !strcmp(input, "off")) host.mode = 0;',self.header)
        self.assertEqual(self.header.count('clock64()'),4)
        for line in self.header.splitlines():
            if 'clock64()' in line:self.assertIn('timing',line)
        self.assertIn('host.mode == 2',self.header)

    def test_reuse_capacity_and_coverage_guards(self):
        for guard in ['host.pending || host.poisoned','sources > SLOTS*128',
                      'c.source != source','seen != host.expected','host.poisoned = true']:
            self.assertIn(guard,self.header)
        self.assertIn('cudaPointerGetAttributes',(HERE/'QualifiedProfileLifecycle.cu').read_text())

    def test_compile_zero_projection_matches_original(self):
        source=self.profile
        start=source.index('\n#ifndef TLC_FOCUSED_PROFILE')
        end=source.index('\n#endif',source.index('#else',start))+len('\n#endif')
        source=source[:start]+source[end:]
        while 'FOCUSED(' in source:
            start=source.index('FOCUSED(');end=start+len('FOCUSED(');depth=1
            while depth:
                if source[end]=='(':depth+=1
                elif source[end]==')':depth-=1
                end+=1
            source=source[:start]+source[end:]
        self.assertEqual(re.findall(r'\S+',self.original),re.findall(r'\S+',source))

    def test_unique_anchor_rejects_source_drift(self):
        broken=self.original.replace('    if (err == cudaSuccess && fusedTimer.enabled) {','    if (fusedTimer.enabled && err == cudaSuccess) {')
        with self.assertRaises(ValueError):transform(broken)


if __name__=='__main__':unittest.main()
