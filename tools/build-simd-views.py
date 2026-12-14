#!/usr/bin/env python3
"""Build production indexed SIMD views and direct controls, without LTO.
Usage: python3 tools/build-simd-views.py avx2 avx512 sm_89
Compile/assemble only; run check-simd-views-cuda for GPU execution.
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
    out = ROOT / 'target/simd-views-foundation' / suffix
    out.mkdir(parents=True, exist_ok=True)
    commands = []

    def run(command, log, negative=False):
        result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / log).write_text(result.stdout)
        commands.append({'command': command, 'exit': result.returncode, 'log': log})
        (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        if (result.returncode != 0) != negative:
            raise RuntimeError(log + '\n' + result.stdout)
        return result.stdout

    # Build actual common, retaining the established NVPTX metadata/rlib pairing.
    run([sys.executable, 'tools/build-simd.py', target], 'common-build.log')
    base = ROOT / 'target/simd-foundation' / suffix
    original = next(c['command'] for c in json.loads((base / 'commands.json').read_text())
                    if c['command'][0] == 'rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler = original[:original.index('--crate-name=simd_kernels')]
    device = target.startswith('sm_')
    assembly = out / ('kernels.ptx' if device else 'kernels.s')
    run(compiler + ['--crate-name=simd_views_kernels', '--crate-type=' + ('cdylib' if device else 'lib'),
                    str(ROOT / 'tools/simd-views-kernels.rs'),
                    '--emit=llvm-ir=' + str(out / 'kernels.ll') + ',asm=' + str(assembly)], 'rustc.log')
    ir = (out / 'kernels.ll').read_text()
    calls = [line.strip() for line in ir.splitlines() if re.search(r'\bcall\b', line)
             and not any(part in line for part in ['llvm.', ' asm '])]
    if calls:
        raise RuntimeError('ordinary calls remain: ' + str(calls))
    report = {'target': target, 'ordinary_calls': calls}
    if device:
        binary = 'sm_89' if target == 'sm_70' else target
        run(['ptxas', '-arch=' + binary, '-O3', '-v', str(assembly), '-o', str(out / 'kernels.cubin')], 'ptxas.log')
        sass = run(['cuobjdump', '--dump-sass', str(out / 'kernels.cubin')], 'kernels.sass')
        resources = run(['cuobjdump', '--dump-resource-usage', str(out / 'kernels.cubin')], 'resources.log')
        pieces = re.split(r'Function : (\w+)', sass)
        functions = {pieces[i]: pieces[i + 1] for i in range(1, len(pieces), 2)}
        words = {name: re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/', body) for name, body in functions.items()}
        usage = {name: {'registers': int(reg), 'stack': int(stack), 'local': int(local)}
                 for name, reg, stack, local in re.findall(
                     r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)', resources)}
        if set(functions) != {'global_direct', 'global_view', 'shared_direct', 'shared_view'} or set(usage) != set(functions):
            raise RuntimeError('missing view/control fixture')
        if any(v['stack'] or v['local'] for v in usage.values()):
            raise RuntimeError('unexpected GPU storage: ' + resources)
        for name in ['global_view', 'shared_view']:
            expected = ['LDG.E.128', 'STG.E.128'] if name == 'global_view' else ['LDS.128', 'STS.128']
            if any(op not in functions[name] for op in expected):
                raise RuntimeError('lost vector/address-space access in ' + name)
        parity = {name: words[name + '_direct'] == words[name + '_view'] for name in ['global', 'shared']}
        if not parity['shared']:
            raise RuntimeError('shared view differs from direct control; inspect SASS')
        # Full global partition/tail controls can differ in predication/register
        # assignment. Record that difference instead of claiming exact parity.
        report.update(binary_sm=binary, parity=parity, resources=usage,
                      word_hashes={n: hashlib.sha256(''.join(w).encode()).hexdigest() for n, w in words.items()},
                      memory={n: [line.strip() for line in text.splitlines()
                                  if re.search(r'\b(?:LDG|STG|LDS|STS|LD|ST)(?:\.|\s)', line)]
                              for n, text in functions.items()})
        negative = out / 'unaligned.rs'
        negative.write_text('#![no_std]\nuse clumsy_compute::{Simd128, memory::Global};\n'
                            '#[unsafe(no_mangle)] pub unsafe fn bad(p:*const u32) {\n'
                            '    let m = Global::from(p); let _ = unsafe { Simd128::split_simd::<false>(&m, 4) };\n}\n')
        text = run(compiler + ['--crate-name=unaligned_view', '--crate-type=lib', str(negative),
                               '--emit=llvm-ir=' + str(out / 'unaligned.ll')], 'unaligned.log', negative=True)
        if 'E0080' not in text or 'GPU unaligned packet mode is unavailable' not in text:
            raise RuntimeError('unaligned mode rejected for the wrong reason:\n' + text)
        report['gpu_unaligned_rejected'] = True
    else:
        asm = assembly.read_text()
        report['functions'] = {}
        for width in [128, 256, 512]:
            codes = []
            for prefix in ['direct', 'view']:
                name = prefix + str(width)
                alias = re.search(r'^@' + name + r' = [^\n]*alias [^\n]*@([\w]+)', ir, re.M)
                resolved = alias[1] if alias else name
                match = re.search(r'^' + resolved + r':.*?^\.Lfunc_end\d+:', asm, re.M | re.S)
                if not match:
                    raise RuntimeError('missing assembly for ' + name)
                instructions = [line.strip() for line in match[0].splitlines()
                                if line.startswith('\t') and not line.strip().startswith(('.', '#'))]
                report['functions'][name] = {'resolved': resolved, 'instructions': instructions}
                codes.append(instructions)
            if codes[0] != codes[1]:
                raise RuntimeError('CPU indexed load differs from direct control: ' + str(width))
            report['functions'][str(width) + '_same'] = True
    sources = ['clumsy-compute/src/simd.rs', 'clumsy-compute/src/simd/view.rs',
               'clumsy-compute/src/memory.rs', 'tools/simd-views-kernels.rs', 'tools/build-simd-views.py']
    report['sources'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    report['artifacts'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [out / 'kernels.ll', assembly] + ([out / 'kernels.cubin'] if device else [])}
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('SIMD_VIEWS_BUILD_PASS', suffix, 'no_calls=true', report.get('parity', 'cpu_widths_identical=3'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', nargs='+', choices=TARGETS)
    args = parser.parse_args()
    for target in args.targets:
        build(target)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, StopIteration, RuntimeError) as error:
        raise SystemExit(str(error)) from error
