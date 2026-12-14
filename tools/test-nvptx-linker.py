#!/usr/bin/env python3
"""Exercise the native linker -> native llc shim -> real-tool process chain.

Requires ordinary rustc and Python; no CUDA, LLVM tools or GPU is needed.
"""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = '.exe' if os.name == 'nt' else ''
CHILD = r'''
use std::{env, ffi::OsString, fs, path::PathBuf, process::{self, Command}};
fn record(name: &str, values: impl IntoIterator<Item=OsString>) {
    let mut data = Vec::new();
    for value in values {
        let bytes = value.as_encoded_bytes();
        data.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
    }
    fs::write(PathBuf::from(env::var_os("MOCK_LOG").unwrap()).join(name), data).unwrap();
}
fn main() {
    let exe = env::current_exe().unwrap();
    let stem = exe.file_stem().unwrap();
    let role = if stem == "llc" { "llc" } else if stem == "opt" { "opt" } else { "linker" };
    record(&format!("{role}.args"), env::args_os().skip(1));
    record(&format!("{role}.path"), [env::var_os("PATH").unwrap()]);
    record(&format!("{role}.exe"), [exe.into_os_string()]);
    if role != "linker" {
        println!("real {role} stdout");
        eprintln!("real {role} stderr");
        let key = if role == "llc" { "MOCK_LLC_EXIT" } else { "MOCK_OPT_EXIT" };
        process::exit(env::var(key).unwrap_or_else(|_| "0".into()).parse().unwrap());
    }
    let optimized = Command::new("opt").args([
        "linked module.bc", "-o", "optimized module.bc", "--passes=default<O3>,internalize,globaldce"
    ]).status().unwrap();
    if !optimized.success() { process::exit(optimized.code().unwrap_or(1)); }
    let status = Command::new("llc").args([
        "--mcpu", "sm_89", "--mattr=+ptx88", "module with spaces.bc", "-o", "output with spaces.ptx"
    ]).status().unwrap();
    process::exit(status.code().unwrap_or(1));
}
'''


def records(path):
    data = path.read_bytes()
    result = []
    offset = 0
    while offset < len(data):
        size, = struct.unpack_from('<Q', data, offset)
        offset += 8
        result.append(data[offset:offset + size])
        offset += size
    assert offset == len(data)
    return result


class NativeLinkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'target').mkdir(exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(prefix='nvptx native tests ', dir=ROOT / 'target')
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        compiler = os.environ.get('RUSTC', 'rustc')
        cls.wrapper = cls.root / ('wrapper' + SUFFIX)
        cls.child = cls.root / ('child' + SUFFIX)
        source = cls.root / 'child.rs'
        source.write_text(CHILD)
        for src, output in [(ROOT / 'clumsy-kernels/artifact/src/nvptx_linker/driver.rs', cls.wrapper), (source, cls.child)]:
            subprocess.run([compiler, '--edition=2024', str(src), '-o', str(output)], cwd=ROOT, check=True)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='case ', dir=self.root)
        self.addCleanup(self.directory.cleanup)
        self.case = Path(self.directory.name)
        self.native = self.case / 'native wrappers'
        self.shims = self.native / 'nvptx-scheduler'
        self.real = self.case / 'real llvm tools'
        self.backend = self.case / 'bitcode linker'
        self.log = self.case / 'records'
        for path in [self.shims, self.real, self.backend, self.log]:
            path.mkdir(parents=True)
        self.linker = self.native / ('nvptx-linker' + SUFFIX)
        shutil.copy2(self.wrapper, self.linker)
        shutil.copy2(self.wrapper, self.shims / ('llc' + SUFFIX))
        shutil.copy2(self.wrapper, self.shims / ('opt' + SUFFIX))
        shutil.copy2(self.child, self.real / ('llc' + SUFFIX))
        shutil.copy2(self.child, self.real / ('opt' + SUFFIX))
        shutil.copy2(self.child, self.backend / ('llvm-bitcode-linker' + SUFFIX))
        self.env = dict(os.environ)
        for key in ['CLUMSY_NVPTX_LLC', 'CLUMSY_NVPTX_OPT', 'CLUMSY_NVPTX_OPT_PLUGIN', 'CLUMSY_NVPTX_BITCODE_LINKER']:
            self.env.pop(key, None)
        self.env.update(PATH=os.pathsep.join([str(self.real), str(self.backend), self.env.get('PATH', '')]),
                        MOCK_LOG=str(self.log))

    def invoke(self, *args, env=None, code=0):
        result = subprocess.run([str(self.linker), *args], cwd=self.case,
                                env=self.env | (env or {}), capture_output=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def test_arguments_flags_spaces_and_child_only_environment(self):
        args = ['--target', 'nvptx64-nvidia-cuda', '--output', 'file with spaces.ptx',
                '@response file.rsp', '', 'literal "quote" and $(no shell)', 'unicode-λ']
        before = dict(os.environ)
        result = self.invoke(*args)
        self.assertEqual(records(self.log / 'linker.args'), [os.fsencode(x) for x in args])
        expected = ['-pre-RA-sched=list-ilp', '-enable-misched=true', '-misched-prera-direction=topdown',
                    '--mcpu', 'sm_89', '--mattr=+ptx88', 'module with spaces.bc', '-o', 'output with spaces.ptx']
        self.assertEqual(records(self.log / 'llc.args'), [os.fsencode(x) for x in expected])
        self.assertEqual(records(self.log / 'opt.args'), [b'linked module.bc', b'-o', b'optimized module.bc',
                         b'--passes=default<O3>,internalize,globaldce'])
        path, = records(self.log / 'linker.path')
        parts = os.fsdecode(path).split(os.pathsep)
        self.assertTrue(Path(parts[0].strip('"')).samefile(self.shims))
        self.assertEqual(os.pathsep.join(parts[1:]), self.env['PATH'])
        self.assertEqual(os.environ, before)
        self.assertIn(b'real llc stdout', result.stdout)
        self.assertIn(b'real llc stderr', result.stderr)

    def test_explicit_response_aware_delegate_receives_literal_arguments(self):
        delegate = self.case / ('response aware linker' + SUFFIX)
        shutil.copy2(self.child, delegate)
        self.invoke('@literal response.rsp', env={'CLUMSY_NVPTX_BITCODE_LINKER': str(delegate)})
        actual, = records(self.log / 'linker.exe')
        self.assertTrue(Path(os.fsdecode(actual)).samefile(delegate))
        self.assertEqual(records(self.log / 'linker.args'), [b'@literal response.rsp'])

    def test_child_failure_status_propagates(self):
        self.invoke(env={'MOCK_LLC_EXIT': '17'}, code=17)

    def test_plugin_is_opt_in_and_opt_failure_stops_codegen(self):
        plugin = self.case / 'native plugin with spaces.so'
        self.invoke(env={'CLUMSY_NVPTX_OPT_PLUGIN': str(plugin), 'MOCK_OPT_EXIT': '19'}, code=19)
        self.assertEqual(records(self.log / 'opt.args')[:2], [b'-load-pass-plugin', os.fsencode(plugin)])
        self.assertFalse((self.log / 'llc.args').exists())

    def test_missing_opt_and_cross_role_recursion_fail(self):
        (self.real / ('opt' + SUFFIX)).unlink()
        result = self.invoke(code=1)
        self.assertIn(b'cannot find opt', result.stderr)
        if os.name != 'nt':
            os.symlink(self.linker, self.real / 'opt')
            self.assertIn(b'resolves back', self.invoke(code=1).stderr)

    def test_missing_tools_shim_and_recursive_selection_fail_clearly(self):
        result = self.invoke(env={'PATH': str(self.case / 'absent')}, code=1)
        self.assertIn(b'cannot find llc', result.stderr)
        result = self.invoke(env={'PATH': str(self.shims) + os.pathsep + self.env['PATH']}, code=1)
        self.assertIn(b'resolves back', result.stderr)
        (self.shims / ('llc' + SUFFIX)).unlink()
        result = self.invoke(code=1)
        self.assertIn(b'native llc shim is missing', result.stderr)

    def test_direct_shim_requires_its_linker(self):
        for name in ['llc', 'opt']:
            result = subprocess.run([str(self.shims / (name + SUFFIX))], env=self.env,
                                    capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIn(f'invoke the {name} shim through nvptx-linker'.encode(), result.stderr)

    @unittest.skipIf(os.name == 'nt', 'arbitrary non-UTF-8 argument bytes are a Unix interface')
    def test_non_utf8_arguments_are_preserved(self):
        self.invoke(b'input-\xff.bc')
        self.assertEqual(records(self.log / 'linker.args'), [b'input-\xff.bc'])

    @unittest.skipUnless(os.name == 'nt', 'Windows executable search order')
    def test_flat_llvm_directory_cannot_bypass_the_shim(self):
        shutil.copy2(self.child, self.backend / 'llc.exe')
        result = self.invoke(code=1)
        self.assertIn(b'would bypass scheduling', result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
