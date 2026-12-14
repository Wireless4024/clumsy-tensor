#!/usr/bin/env python3
"""LLVM-23 NoAlias lowering regression tests; no GPU or Cargo build required.

Run explicitly: python3 tools/test-noalias-plugin.py
Uses LLVM_CONFIG (default llvm-config-23) and CXX (default clang++).
"""
from pathlib import Path
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).absolute().parents[1]
OWNER = ROOT / 'clumsy-kernels/artifact/src/native'
MARKER = '__clumsy_noalias_load_requires_plugin'


def fixture(backend):
    triple = 'nvptx64-nvidia-cuda' if backend == 'cuda' else 'amdgcn-amd-amdhsa'
    text = f'target triple = "{triple}"\n'
    text += f'declare void @{MARKER}(ptr, ptr, i64, i64)\n'
    text += 'declare void @unknown(ptr, ptr)\n'
    text += '''define i32 @ordinary(ptr %input, ptr %output) {
  %p = addrspacecast ptr %input to ptr addrspace(1)
  %q = addrspacecast ptr %output to ptr addrspace(1)
  %first = load i32, ptr addrspace(1) %p, align 4
  store i32 7, ptr addrspace(1) %q, align 4
  %second = load i32, ptr addrspace(1) %p, align 4
  %sum = add i32 %first, %second
  ret i32 %sum
}
'''
    for name, effect, second in [
        ('marked', 'store i32 7, ptr addrspace(1) %q, align 4', '%input'),
        ('mixed_call', 'call void @unknown(ptr %input, ptr %output)', '%input'),
        ('compare_exchange', '%result = cmpxchg ptr addrspace(1) %q, i32 -1, i32 7 monotonic monotonic', '%input'),
        ('overlapping_readers', 'store i32 7, ptr addrspace(1) %q, align 4', '%also_input'),
    ]:
        text += f'''define i32 @{name}(ptr %input, ptr %output, ptr %also_input) {{
  %a = alloca i32
  %b = alloca i32
  call void @{MARKER}(ptr %a, ptr %input, i64 4, i64 4)
  %first = load i32, ptr %a, align 4
  %q = addrspacecast ptr %output to ptr addrspace(1)
  {effect}
  call void @{MARKER}(ptr %b, ptr {second}, i64 4, i64 4)
  %second = load i32, ptr %b, align 4
  %sum = add i32 %first, %second
  ret i32 %sum
}}
'''
    for width, alignment in [(3, 1), (12, 4), (16, 16)]:
        text += f'''define void @width{width}(ptr %input, ptr %output) {{
  call void @{MARKER}(ptr %output, ptr %input, i64 {width}, i64 {alignment})
  ret void
}}
'''
    if backend == 'hip':
        for name in ['a', 'b']:
            text = text.replace(f'%{name} = alloca i32',
                f'%{name}.private = alloca i32, addrspace(5)\n'
                f'  %{name} = addrspacecast ptr addrspace(5) %{name}.private to ptr')
    return text


class NoAliasPluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'target').mkdir(exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(prefix='noalias-plugin-test-', dir=ROOT / 'target')
        cls.addClassCleanup(cls.directory.cleanup)
        cls.work = Path(cls.directory.name)
        config = os.environ.get('LLVM_CONFIG', 'llvm-config-23')

        def query(*args):
            return subprocess.check_output([config, *args], text=True).strip()

        if query('--version').split('.')[0] != '23':
            raise RuntimeError('NoAlias pass tests require LLVM 23')
        cls.opt = str(Path(query('--bindir')) / ('opt.exe' if os.name == 'nt' else 'opt'))
        source = cls.work / 'plugin.cpp'
        source.write_text((OWNER / 'noalias.h').read_text() + '\n' + (OWNER / 'plugin.cpp').read_text())
        cls.plugin = cls.work / ('clumsy_native.dll' if os.name == 'nt' else 'libclumsy_native.so')
        flags = [flag for flag in shlex.split(query('--cxxflags', '--quote-paths')) if not flag.startswith('-std=')]
        command = [os.environ.get('CXX', 'clang++'), '-std=c++20', '-shared', *flags]
        if os.name == 'nt':
            command.extend(shlex.split(query('--ldflags', '--libs', '--system-libs', '--quote-paths')))
        else:
            command.append('-fPIC')
        if sys.platform == 'darwin':
            command.extend(['-Wl,-flat_namespace', '-Wl,-undefined,dynamic_lookup'])
        subprocess.run([*command, str(source), '-o', str(cls.plugin)], check=True, capture_output=True)

    def lower(self, text, pipeline):
        return subprocess.run([self.opt, '--disable-symbolication', '-load-pass-plugin', str(self.plugin),
            '-passes=' + pipeline, '-verify-each', '-S', '-o', '-'], input=text,
            text=True, capture_output=True, timeout=30)

    def body(self, text, name):
        match = re.search(r'^define\b[^\n]*@' + name + r'\([^\n]*\).*?^}', text, re.M | re.S)
        self.assertIsNotNone(match, name)
        return match.group()

    def test_metadata_changes_alias_analysis_and_keeps_mixed_accesses_conservative(self):
        for backend in ['cuda', 'hip']:
            for pipeline in ['clumsy-noalias,default<O3>', 'default<O3>']:
                with self.subTest(backend=backend, pipeline=pipeline):
                    result = self.lower(fixture(backend), pipeline)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn(MARKER, result.stdout)
                    for name, count in [('ordinary', 2), ('marked', 1), ('mixed_call', 2),
                                        ('compare_exchange', 2), ('overlapping_readers', 2)]:
                        body = self.body(result.stdout, name)
                        self.assertEqual(len(re.findall(r'load i32, ptr addrspace\(1\)', body)), count, body)
                        self.assertNotIn('alloca', body)
                    for name, operation in [('mixed_call', 'call void @unknown'), ('compare_exchange', 'cmpxchg')]:
                        line = next(line for line in self.body(result.stdout, name).splitlines() if operation in line)
                        self.assertNotIn('!noalias', line)
                    readers = self.body(result.stdout, 'overlapping_readers')
                    scopes = re.findall(r'load i32[^\n]*!alias.scope !(\d+)', readers)
                    self.assertEqual(len(scopes), 2, readers)
                    self.assertEqual(scopes[0], scopes[1], readers)

    def test_o0_also_consumes_markers_and_preserves_transfer_width_and_alignment(self):
        for backend in ['cuda', 'hip']:
            with self.subTest(backend=backend):
                result = self.lower(fixture(backend), 'default<O0>')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(MARKER, result.stdout)
                for width, representation, alignment in [(3, '<3 x i8>', 1), (12, '<3 x i32>', 4), (16, '<4 x i32>', 16)]:
                    body = self.body(result.stdout, f'width{width}')
                    self.assertIn(f'load {representation}, ptr addrspace(1)', body)
                    self.assertIn(f'align {alignment}, !alias.scope', body)
                    self.assertIn('!noalias', body)

    def test_invalid_transfer_fails_before_codegen(self):
        for width, alignment in [(0, 4), (4, 3), (4294967296, 4)]:
            with self.subTest(width=width, alignment=alignment):
                source = fixture('cuda').replace('i64 4, i64 4)', f'i64 {width}, i64 {alignment})', 1)
                result = self.lower(source, 'clumsy-noalias')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Clumsy NoAlias load: transfer width and alignment must be valid constants', result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
