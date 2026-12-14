#!/usr/bin/env python3
"""Build actual launch-query and grid-stride consumers, without LTO.
Usage: python3 tools/build-execution.py generic avx2 avx512 sm_70 sm_89
GPU execution is separate: tools/check-execution-cuda.cpp.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ['generic', 'avx2', 'avx512', 'native', 'sm_70', 'sm_80', 'sm_89', 'sm_90', 'sm_100a', 'sm_120a']


def build(target):
    suffix = target
    out = ROOT / 'target/execution-foundation' / suffix
    out.mkdir(parents=True, exist_ok=True)
    commands = []

    def run(command, log):
        result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / log).write_text(result.stdout)
        commands.append({'command': command, 'exit': result.returncode, 'log': log})
        (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        if result.returncode:
            raise RuntimeError(log + '\n' + result.stdout[-10000:])
        return result.stdout

    run([sys.executable, 'tools/build-simd.py', target], 'compute.log')
    prior = json.loads((ROOT / 'target/simd-foundation' / suffix / 'commands.json').read_text())
    command = next(c['command'] for c in prior if c['command'][0] == 'rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler = command[:command.index('--crate-name=simd_kernels')]
    gpu = target.startswith('sm_')
    fixture = ['--crate-name=execution_kernels', '--crate-type=' + ('cdylib' if gpu else 'lib'), str(ROOT / 'tools/execution-kernels.rs')]
    assembly = out / ('prelink.ptx' if gpu else 'kernels.s')
    run(compiler + fixture + ['--emit=llvm-ir=' + str(out / 'kernels.ll') + ',asm=' + str(assembly)], 'compile.log')
    ir = (out / 'kernels.ll').read_text()
    report = {'target': target, 'separate_crates': True, 'lto': False}
    report['ordinary_ir_calls'] = [line.strip() for line in ir.splitlines() if not line.lstrip().startswith(';') and re.search(r'\bcall\b', line) and not any(v in line for v in ['llvm.', ' asm '])]
    if gpu:
        run(compiler + fixture + ['--emit=link', '-C', 'strip=debuginfo', '-o', str(out / 'kernels.ptx')], 'link.log')
        binary = 'sm_89' if target == 'sm_70' else target
        run(['ptxas', '-arch=' + binary, '-O3', '-v', str(out / 'kernels.ptx'), '-o', str(out / 'kernels.cubin')], 'ptxas.log')
        sass = run(['cuobjdump', '--dump-sass', str(out / 'kernels.cubin')], 'kernels.sass')
        resources = run(['cuobjdump', '--dump-resource-usage', str(out / 'kernels.cubin')], 'resources.log')
        pieces = re.split(r'Function : (\w+)', sass)
        bodies = {pieces[i]: pieces[i+1] for i in range(1, len(pieces), 2)}
        words = {n: re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/', s) for n, s in bodies.items()}
        report['resources'] = {n: {'registers': int(r), 'stack': int(s), 'local': int(l)} for n, r, s, l in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)', resources)}
        report['parity'] = {'index': words['index_port'] == words['index_direct'], 'scalar_loop': words['scalar_add'] == words['scalar_direct']}
        report['functions'] = {n: {'word_hash': hashlib.sha256(''.join(words[n]).encode()).hexdigest(), 'slots': len(words[n]) // 2} for n in words}
        report['binary_sm'] = binary
        report['packet_vector_io'] = all(op in bodies['packet_add'] for op in ['LDG.E.128', 'STG.E.128'])
        if not report['packet_vector_io']:
            raise RuntimeError('Packet loop lost vector IO; inspect emitted SASS')
        if any(v['stack'] or v['local'] for v in report['resources'].values()):
            raise RuntimeError('GPU temporary storage remains; inspect resource report')
        # Record complete stream differences, rather than assert universal parity.
    else:
        asm = assembly.read_text()
        report['functions'] = {}
        for name in ['index', 'stride', 'scalar_add', 'scalar_direct', 'packet_add']:
            resolved = name
            for _ in range(4):
                alias = re.search(r'^@' + resolved + r' = [^\n]*alias [^\n]*@(\w+)', ir, re.M)
                if not alias:
                    break
                resolved = alias[1]
            body = re.search(r'^define [^\n]*@' + resolved + r'\([^\n]*\).*?^}', ir, re.M | re.S)
            code = re.search(r'^' + resolved + r':.*?^\.Lfunc_end\d+:', asm, re.M | re.S)
            if not body or not code:
                raise RuntimeError('Missing CPU symbol ' + name)
            instructions = [s.strip() for s in code[0].splitlines() if s.startswith('\t') and not s.strip().startswith(('.', '#'))]
            report['functions'][name] = {'resolved': resolved, 'instructions': instructions}
            if name in ['index', 'stride'] and not re.search(r'ret i64 ' + ('0' if name == 'index' else '1') + r'\b', body[0]):
                raise RuntimeError('CPU query did not reduce to a constant')
        report['parity'] = {'scalar_loop': report['functions']['scalar_add']['instructions'] == report['functions']['scalar_direct']['instructions']}
        report['constant_cpu_queries'] = True
    files = ['clumsy-compute/src/execution.rs', 'clumsy-compute/src/lib.rs', 'clumsy-compute/tests/common/execution.rs', 'tools/execution-kernels.rs']
    report['sources'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('EXECUTION_BUILD_PASS', suffix, report['parity'], 'ordinary_ir_calls=' + str(len(report['ordinary_ir_calls'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', nargs='+', choices=TARGETS)
    args = parser.parse_args()
    for target in args.targets:
        build(target)
