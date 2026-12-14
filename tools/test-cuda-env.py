#!/usr/bin/env python3
"""Source-helper regression tests; no GPU, Rust compiler, or third-party modules needed.
Run: python3 tools/test-cuda-env.py
"""
from pathlib import Path
import json, os, shutil, subprocess, sys, tempfile, unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tools/cuda-env.sh'
FLAGS = 'CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS'
WRAPPER = ROOT / 'target/nvptx-linker' / ('nvptx-linker.exe' if os.name == 'nt' else 'nvptx-linker')
PLUGIN = ROOT / 'target/nvptx-linker' / ('clumsy_native.dll' if os.name == 'nt' else 'libclumsy_native.so')
BASH = shutil.which('bash')
MOCK = r'''
import json, os, sys
from pathlib import Path
tool = Path(sys.argv[0]).name
with open(os.environ['MOCK_LOG'], 'a') as log:
    log.write(json.dumps([tool, sys.argv[1:]]) + '\n')
if tool == 'xtask':
    assert sys.argv[1:3] == ['nvptx-linker', '--root'] and sys.argv[4:] in [[], ['--noalias']]
    if os.environ.get('MOCK_XTASK_FAIL'): sys.exit(1)
    print(Path(sys.argv[3]) / 'target/nvptx-linker' / ('nvptx-linker.exe' if os.name == 'nt' else 'nvptx-linker'))
    if '--noalias' in sys.argv:
        if os.environ.get('MOCK_PLUGIN_FAIL'): sys.exit(1)
        print(Path(sys.argv[3]) / 'target/nvptx-linker' / ('clumsy_native.dll' if os.name == 'nt' else 'libclumsy_native.so'))
elif tool == 'rustc':
    assert sys.argv[1:] == ['--target', 'nvptx64-nvidia-cuda', '--print', 'target-cpus']
    if os.environ.get('MOCK_RUSTC_FAIL'): sys.exit(1)
    print('Available CPUs for this target:')
    for sm in os.environ.get('MOCK_CPUS', 'sm_80 sm_89 sm_90 sm_100 sm_120').split():
        print('    ' + sm)
else:
    if os.environ.get('MOCK_SMI_FAIL'): sys.exit(1)
    if 'MOCK_SMI_RAW' in os.environ:
        print(os.environ['MOCK_SMI_RAW']); sys.exit(0)
    assert '--query-gpu=uuid,compute_cap' in sys.argv
    assert '--format=csv,noheader,nounits' in sys.argv
    devices = json.loads(os.environ.get('MOCK_GPUS', '[["GPU-first", "8.9", "0000:01:00.0"]]'))
    selected = next((a[len('--id='):] for a in sys.argv if a.startswith('--id=')), None)
    if selected is not None:
        devices = [gpu for i, gpu in enumerate(devices) if selected in [str(i), gpu[0], gpu[2]]]
        if not devices: sys.exit(1)
    for uuid, cap, _ in devices: print(uuid + ', ' + cap)
'''


class CudaEnvTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'target').mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix='cuda-env-test-', dir=ROOT / 'target')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.bin = self.root / 'bin'; self.bin.mkdir()
        for name in ['rustc', 'nvidia-smi', 'xtask']:
            path = self.bin / name
            path.write_text('#!' + sys.executable + '\n' + MOCK)
            path.chmod(0o700)
        self.env = dict(os.environ)
        for key in [FLAGS, 'CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER', 'RUSTFLAGS', 'RUSTC', 'CARGO_ENCODED_RUSTFLAGS', 'CUDA_VISIBLE_DEVICES',
            'BASH_ENV', 'ENV', 'SHELLOPTS', 'BASHOPTS', 'CLUMSY_XTASK', 'CLUMSY_NVPTX_OPT_PLUGIN', 'CLUMSY_NATIVE_PLUGIN']:
            self.env.pop(key, None)
        self.env.update(PATH=str(self.bin), MOCK_LOG=str(self.root / 'calls'),
                        CLUMSY_XTASK=str(self.bin / 'xtask'), MOCK_LINKER=str(WRAPPER), MOCK_PLUGIN=str(PLUGIN))

    def shell(self, body, extra=None, code=0):
        env = self.env | (extra or {})
        result = subprocess.run([BASH, '--noprofile', '--norc', '-c',
            'helper=$1; shift\nset -euo pipefail\n' + body, 'cuda-env-test', str(SCRIPT)],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def calls(self):
        path = self.root / 'calls'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def unchanged_failure(self, extra=None, args=''):
        return self.shell('''
before=$(export -p)
options=$(set +o); traps=$(trap -p); functions=$(declare -F); directory=$PWD; original_ifs=$IFS
if source "$helper" ''' + args + '''; then printf 'unexpected success\n'; exit 90; fi
[[ $(export -p) == "$before" && $(set +o) == "$options" && $(trap -p) == "$traps" ]]
[[ $(declare -F) == "$functions" && $PWD == "$directory" && $IFS == "$original_ifs" ]]
printf 'CALLER_CONTINUES\n'
''', extra)

    def test_single_gpu_exports_one_target_setting_without_shell_changes(self):
        result = self.shell('''
options=$(set +o); traps=$(trap -p); functions=$(declare -F); directory=$PWD; original_ifs=$IFS
source "$helper"
[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == "-C target-cpu=sm_89 --cfg=clumsy_noalias_plugin -Clinker=$MOCK_LINKER" ]]
[[ $CLUMSY_NVPTX_OPT_PLUGIN == "$MOCK_PLUGIN" && $CLUMSY_NATIVE_PLUGIN == "$MOCK_PLUGIN" ]]
[[ $(set +o) == "$options" && $(trap -p) == "$traps" && $(declare -F) == "$functions" ]]
[[ $PWD == "$directory" && $IFS == "$original_ifs" ]]
[[ ! ${RUSTFLAGS+x} && ! ${CARGO_ENCODED_RUSTFLAGS+x} && ! ${CUDA_VISIBLE_DEVICES+x} ]]
declare -p CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS
''')
        self.assertIn('declare -x ', result.stdout)
        self.assertIn('GPU-first -> sm_89', result.stderr)

    def test_repeated_sourcing_and_gpu_change_replace_only_sm_options(self):
        devices = [['GPU-first', '8.9', '0000:01:00.0'], ['GPU-second', '8.0', '0000:02:00.0']]
        flags = ('-C target-cpu=sm_70 -Ctarget-cpu=sm_90 --codegen=target-cpu=sm_80 '
            '--codegen target-cpu=sm_89 -C target-feature=+ptx87 -C debuginfo=0 --cfg=demo -L /literal/*')
        result = self.shell('''
set -- sentinel 'positional with spaces'
source "$helper" --gpu 0
first=$CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS
source "$helper" --gpu GPU-first
[[ $first == "$CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS" ]]
source "$helper" --gpu 0000:02:00.0
[[ $# == 2 && $1 == sentinel && $2 == 'positional with spaces' ]]
printf '%s\n' "$CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS"
''', {'MOCK_GPUS': json.dumps(devices), FLAGS: flags})
        self.assertEqual(result.stdout.strip(),
            '-C target-feature=+ptx87 -C debuginfo=0 --cfg=demo -L /literal/* -C target-cpu=sm_80'
            f' --cfg=clumsy_noalias_plugin -Clinker={WRAPPER}')
        selectors = [args[0] for tool, args in self.calls() if tool == 'nvidia-smi']
        self.assertEqual(selectors, ['--id=0', '--id=GPU-first', '--id=0000:02:00.0'])

    def test_zero_multiple_and_invalid_gpu_selection_fail_atomically(self):
        for devices in [[], [['GPU-first', '8.9', 'a'], ['GPU-second', '8.9', 'b']]]:
            with self.subTest(devices=devices):
                self.unchanged_failure({'MOCK_GPUS': json.dumps(devices), FLAGS: '-C opt-level=3'})
        self.unchanged_failure(args='--gpu missing')

    def test_malformed_capabilities_are_not_guessed(self):
        for raw in ['GPU-first, N/A', 'GPU-first, 8', 'GPU-first, 8.90', 'GPU-first, 08.9',
            'GPU-first, 0.9', 'GPU-first, -8.9', 'GPU-first, 8.9, extra', 'nonsense',
            'GPU-first, 8.9\nGPU-second, 8.0']:
            with self.subTest(raw=raw): self.unchanged_failure({'MOCK_SMI_RAW': raw})
        self.shell('source "$helper" --no-scheduler-overrides\n[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == "-C target-cpu=sm_120" ]]',
            {'MOCK_SMI_RAW': '  GPU-first , 12.0\r\n'})

    def test_global_flag_overrides_are_rejected_even_when_empty(self):
        for key in ['RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS']:
            for value in ['', '-C opt-level=2']:
                with self.subTest(key=key, value=value): self.unchanged_failure({key: value})
        self.assertEqual(self.calls(), [])

    def test_visibility_requires_explicit_physical_selector_and_is_not_changed(self):
        for value in ['', '-1', '0', 'GPU-first', '1,0']:
            with self.subTest(value=value): self.unchanged_failure({'CUDA_VISIBLE_DEVICES': value})
        self.shell('source "$helper" --gpu GPU-first\n[[ $CUDA_VISIBLE_DEVICES == 1,0 ]]',
            {'CUDA_VISIBLE_DEVICES': '1,0'})

    def test_tool_failures_and_unadvertised_sm_do_not_export(self):
        for env in [{'MOCK_SMI_FAIL': '1'}, {'MOCK_RUSTC_FAIL': '1'}, {'MOCK_CPUS': 'sm_89a sm_890'},
            {'RUSTC': str(self.bin / 'missing-rustc')}]:
            with self.subTest(env=env): self.unchanged_failure(env)
        (self.bin / 'nvidia-smi').unlink()
        self.unchanged_failure()

    def test_respects_explicit_rustc_path(self):
        compiler = self.bin / 'compiler with spaces'
        compiler.write_text('#!/bin/sh\nprintf "Available CPUs:\\n    sm_89\\n"\n')
        compiler.chmod(0o700)
        self.shell('source "$helper"', {'RUSTC': str(compiler)})

    def test_no_eval_globbing_or_ifs_leak(self):
        marker = self.root / 'must-not-exist'
        flags = '-C target-feature=+ptx87 --cfg=$(touch ' + str(marker) + ') -L *'
        result = self.shell('IFS=:; source "$helper" --gpu 0; [[ $IFS == : ]]; printf "%s" "$CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS"',
            {FLAGS: flags})
        self.assertEqual(result.stdout, flags + f' -C target-cpu=sm_89 --cfg=clumsy_noalias_plugin -Clinker={WRAPPER}')
        self.assertFalse(marker.exists())

    def test_optout_removes_only_our_wrapper_and_allows_reenable(self):
        self.shell('''
source "$helper" --gpu 0
tuned=$CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS
source "$helper" --gpu 0 --no-scheduler-overrides
[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == '--cfg=demo -C target-cpu=sm_89' ]]
[[ ! ${CLUMSY_NVPTX_OPT_PLUGIN+x} && ! ${CLUMSY_NATIVE_PLUGIN+x} ]]
source "$helper" --gpu 0
[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == "$tuned" ]]
''', {FLAGS: '--cfg=demo'})
        self.shell('''
source "$helper"
source "$helper" --no-scheduler-overrides
[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == '-C linker=custom -C target-cpu=sm_89' ]]
''', {FLAGS: '-C linker=custom'})

    def test_invalid_existing_codegen_flags_are_not_extended(self):
        for flags in ['-C', '--codegen', '-- -C opt-level=3']:
            with self.subTest(flags=flags): self.unchanged_failure({FLAGS: flags})

    def test_native_preparation_failure_preserves_exports(self):
        self.unchanged_failure({'MOCK_XTASK_FAIL': '1', FLAGS: '--cfg=demo'})
        self.unchanged_failure({'MOCK_PLUGIN_FAIL': '1', FLAGS: '--cfg=demo'})
        self.unchanged_failure({'CLUMSY_XTASK': str(self.bin / 'missing-xtask')})

    def test_noalias_optout_keeps_scheduler_and_removes_managed_plugin(self):
        self.shell('''
source "$helper"
source "$helper" --noalias=false
[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == "-C target-cpu=sm_89 -Clinker=$MOCK_LINKER" ]]
[[ ! ${CLUMSY_NVPTX_OPT_PLUGIN+x} && ! ${CLUMSY_NATIVE_PLUGIN+x} ]]
''')
        self.shell('source "$helper" --noalias=false', {'MOCK_PLUGIN_FAIL': '1'})

    def test_stock_and_custom_linker_do_not_prepare_native_tools(self):
        self.shell('source "$helper" --no-scheduler-overrides', {'MOCK_XTASK_FAIL': '1'})
        self.shell('source "$helper"', {FLAGS: '-Clinker=custom', 'MOCK_XTASK_FAIL': '1'})
        self.shell('source "$helper"', {'CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER': 'custom', 'MOCK_XTASK_FAIL': '1'})
        self.assertFalse(any(tool == 'xtask' for tool, _ in self.calls()))

    def test_old_managed_shell_path_is_replaced(self):
        self.shell('source "$helper"\n[[ $CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS == "-C target-cpu=sm_89 --cfg=clumsy_noalias_plugin -Clinker=$MOCK_LINKER" ]]',
                   {FLAGS: f'-Clinker={ROOT}/tools/nvptx-linker'})

    def test_readonly_and_special_variables_are_not_modified(self):
        for declaration in [f'declare -r {FLAGS}=old', f'declare -a {FLAGS}=(old)',
            f'declare -i {FLAGS}=7', f'declare -u {FLAGS}=old',
            f'other=old; declare -n {FLAGS}=other']:
            with self.subTest(declaration=declaration):
                self.shell(declaration + f'''
before=$(declare -p {FLAGS})
if source "$helper" --gpu 0; then exit 90; fi
[[ $(declare -p {FLAGS}) == "$before" ]]
''')
        for name in ['CLUMSY_NVPTX_OPT_PLUGIN', 'CLUMSY_NATIVE_PLUGIN']:
            self.shell(f'''declare -r {name}=old
before=$(export -p)
if source "$helper"; then exit 90; fi
[[ $(export -p) == "$before" && ${name} == old ]]
''')

    def test_usage_errors_help_and_function_collision_do_not_query_gpu(self):
        for args in ['--unknown', '--gpu', '--gpu ""', '--gpu 0 --gpu 1']:
            with self.subTest(args=args): self.unchanged_failure(args=args)
        self.shell('before=$(export -p); source "$helper" --help; [[ $(export -p) == "$before" ]]')
        self.shell('''
__clumsy_cuda_env() { printf 'original'; }
if source "$helper" --gpu 0; then exit 90; fi
[[ $(__clumsy_cuda_env) == original ]]
''')
        self.assertEqual(self.calls(), [])

    def test_direct_execution_reports_source_requirement(self):
        result = subprocess.run([BASH, str(SCRIPT)], cwd=ROOT, env=self.env,
            text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn('source tools/cuda-env.sh', result.stderr)
        self.assertEqual(self.calls(), [])


if __name__ == '__main__':
    if BASH is None: raise SystemExit('Bash is required for the source-helper tests')
    unittest.main(verbosity=2)
