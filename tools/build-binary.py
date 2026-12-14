#!/usr/bin/env python3
"""Build selected binary arithmetic as one PTX module, or inspect its CPU entry without LTO.
Usage: python3 tools/build-binary.py generic avx2 native sm_89 [--panic-messages]
NVPTX uses Cargo's normal device link and matching -Zbuild-std=core.
References: https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html
"""
from pathlib import Path
import argparse, hashlib, json, os, re, runpy, shutil, subprocess
ROOT = Path(__file__).resolve().parents[1]
query_flags = runpy.run_path(str(ROOT / "tools/device_rustflags.py"))["query_flags"]

def build(target, panic_messages=False):
    out = ROOT / 'target/binary-foundation' / (target + ('-panic-messages' if panic_messages else ''))
    out.mkdir(parents=True, exist_ok=True)
    gpu = target.startswith('sm_')
    triple = 'nvptx64-nvidia-cuda' if gpu else 'x86_64-unknown-linux-gnu'
    if gpu:
        # This rebuilt-core PTX 8.7 fixture deliberately keeps panic=abort;
        # verification stays local and strip remains after Cargo's `--` below.
        flags = query_flags(ROOT, 'cuda', '--sm', target, '--ptx', '8.7',
                            '--core', 'rebuilt', '--panic', 'abort', '--debuginfo', '0')
        flags += ['-Z', 'verify-llvm-ir']
    else:
        flags = ['-C', 'opt-level=3', '-C', 'panic=abort', '-C', 'codegen-units=1', '-C', 'debuginfo=0',
            '-C', 'overflow-checks=off', '-C', 'debug-assertions=off', '-Z', 'verify-llvm-ir',
            '-C', 'target-cpu=' + ('native' if target == 'native' else 'x86-64')]
        if target == 'avx2': flags += ['-C', 'target-feature=+avx2,+fma']
        elif target == 'avx512': flags += ['-C', 'target-feature=+avx512f,+avx512bw,+avx512dq,+avx512vl']
    env = dict(os.environ, CARGO_TARGET_DIR=str(out/'cargo'), CARGO_ENCODED_RUSTFLAGS='\x1f'.join(flags))
    commands = []
    def run(cmd, name):
        p = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out/name).write_text(p.stdout)
        commands.append({'command':cmd, 'exit':p.returncode, 'log':name})
        (out/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if p.returncode: raise RuntimeError(name+'\n'+p.stdout[-12000:])
        return p.stdout
    features = ([] if gpu else ['std']) + (['panic-messages'] if panic_messages else [])
    if gpu: features += ['kernel-add','kernel-sub','kernel-mul','kernel-div','dtype-f16','dtype-bf16','dtype-f32','dtype-f64']
    cargo = ['cargo', 'rustc' if gpu else 'build', '-p', 'clumsy-kernels-binary', '--lib', '--release',
        '--target', triple, '--locked', '--offline', '--no-default-features', '--message-format=json']
    if features: cargo += ['--features', ','.join(features)]
    if gpu: cargo += ['-Z', 'build-std=core', '--crate-type=cdylib', '--', '-C', 'strip=debuginfo',
        '--emit=link,llvm-ir='+str(out/'binary.ll')+',asm='+str(out/'binary-ptx.s')]
    text = run(cargo, 'build.jsonl')
    artifacts = [json.loads(s) for s in text.splitlines() if s.startswith('{')]
    artifacts = [a for a in artifacts if a.get('reason') == 'compiler-artifact']
    report = {'target':target, 'panic_messages':panic_messages, 'separate_crates':True, 'lto':False}
    if gpu:
        paths = [Path(f) for a in artifacts if a['target']['name']=='clumsy_kernels_binary' for f in a['filenames']]
        ptx = next((p for p in paths if p.suffix=='.ptx'), None)
        if ptx is None: raise RuntimeError('No linked family PTX in Cargo artifact: '+str(paths))
        shutil.copyfile(ptx, out/'binary.ptx')
        # rustc emits this build's IR directly; cached sibling hashes can contain
        # older export sets. Never choose an arbitrary cached .ll for inspection.
        binary = 'sm_89' if target=='sm_70' else target
        run(['ptxas', '-arch='+binary, '-O3', '-v', str(out/'binary.ptx'), '-o', str(out/'binary.cubin')], 'ptxas.log')
        sass = run(['cuobjdump', '--dump-sass', str(out/'binary.cubin')], 'binary.sass')
        resources = run(['cuobjdump', '--dump-resource-usage', str(out/'binary.cubin')], 'resources.log')
        pieces = re.split(r'Function : (\w+)', sass)
        bodies = {pieces[i]:pieces[i+1] for i in range(1,len(pieces),2)}
        report['functions'] = {n:{'slots':len(re.findall(r'/\*\s*0x[0-9a-f]{16}\s*\*/',s))//2,
            'word_hash':hashlib.sha256(''.join(re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',s)).encode()).hexdigest()} for n,s in bodies.items()}
        report['resources'] = {n:{'registers':int(r),'stack':int(s),'local':int(l)} for n,r,s,l in
            re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)', resources)}
        # Ordinary roles plus explicit traversal recipes share the aggregate ABI.
        sizes={'clumsy_'+op+'_'+dtype+'_'+role:(168 if op=='div' else 160)
            for op in ['add','sub','mul','div'] for dtype in ['f16','bf16','f32','f64']
            for role in ['contiguous','inline_strided','strided',
                'inline_grid_stride1','inline_grid_stride2','packet128']}
        expected=set(sizes)
        if set(bodies)!=expected: raise RuntimeError('Unexpected family exports: '+str(set(bodies)))
        ir_exports=set(re.findall(r'^define\s+[^\n]*@([a-zA-Z0-9_]+)\(', (out/'binary.ll').read_text(), re.M)) & expected
        if ir_exports!=expected: raise RuntimeError('LLVM IR does not contain the complete current export matrix')
        text=(out/'binary.ptx').read_text()
        report['assertfail_present'] = '__assertfail' in text
        report['message_buffer_present'] = '7runtime7message' in text
        if not panic_messages and (report['assertfail_present'] or report['message_buffer_present']):
            raise RuntimeError('Default binary build retained CUDA panic diagnostics')
        report['parameter_bytes']={name:int(size) for name,size in re.findall(
            r'\.visible\s+\.entry\s+(\w+)\(\s*\.param\s+\.align\s+8\s+\.b8\s+\w+\[(\d+)\]\s*\)',text)}
        if report['parameter_bytes']!=sizes: raise RuntimeError('Aggregate parameter ABI differs: '+str(report['parameter_bytes']))
        # Scalar roles retain their zero-stack contract. The optional packet
        # mapper carries general layout state; retain its reported resources
        # for measurement rather than applying the scalar-only expectation.
        if any(v['stack'] or v['local'] for n,v in report['resources'].items() if not n.endswith('_packet128')):
            raise RuntimeError('Unexpected scalar GPU stack/local storage')
        report['binary_sm']=binary
        report['ptx_bytes']=(out/'binary.ptx').stat().st_size
    else:
        extern=[]
        for a in artifacts:
            if a['target']['name'] in ['clumsy_compute','clumsy_kernels_binary']:
                # Current Cargo splits full metadata out of the rlib stub.
                for f in a['filenames']:
                    if f.endswith(('.rlib','.rmeta')): extern += ['--extern', a['target']['name']+'='+f]
        for d in sorted({str(Path(f).parent) for a in artifacts for f in a['filenames']}): extern += ['-L','dependency='+d]
        run(['rustc','--edition=2024','--target',triple]+flags+extern+['--crate-name=binary_kernels','--crate-type=lib',
            str(ROOT/'tools/binary-kernels.rs'),'--emit=asm='+str(out/'binary.s')+',llvm-ir='+str(out/'binary.ll')], 'consumer.log')
        ir=(out/'binary.ll').read_text(); asm=(out/'binary.s').read_text(); funcs={}
        for name in ['add','direct']:
            resolved=name
            for _ in range(4):
                m=re.search(r'^@'+resolved+r' = [^\n]*alias [^\n]*@(\w+)',ir,re.M)
                if not m: break
                resolved=m[1]
            m=re.search(r'^'+resolved+r':.*?^\.Lfunc_end\d+:',asm,re.M|re.S)
            if not m: raise RuntimeError('Missing consumer '+name)
            code=[s.strip() for s in m[0].splitlines() if s.startswith('\t') and not s.strip().startswith(('.','#'))]
            funcs[name]={'resolved':resolved,'instructions':code}
        report['functions']=funcs
        report['matches_direct']=funcs['add']['instructions']==funcs['direct']['instructions']
        report['vector_add']=[s for s in funcs['add']['instructions'] if re.search(r'\bv?addps\b',s)]
        if not report['vector_add']: raise RuntimeError('CPU SIMD Add disappeared')
    files=['clumsy-compute/Cargo.toml','clumsy-kernels/binary/Cargo.toml',
        'clumsy-kernels/binary/src/arguments.rs','clumsy-kernels/binary/src/lib.rs','clumsy-kernels/binary/src/binary.rs',
        'clumsy-kernels/binary/src/exports.rs','clumsy-compute/src/kernel.rs','clumsy-compute/src/runtime.rs',
        'clumsy-compute/src/runtime/message.rs','clumsy-compute/src/device_assert.rs',
        'clumsy-compute/src/lib.rs','clumsy-compute/src/element.rs',
        'clumsy-compute/src/element/mapping.rs','clumsy-compute/src/element/offset.rs','clumsy-compute/src/ops.rs',
        'clumsy-compute/src/raw_tensor.rs','clumsy-compute/src/raw_tensor/mapping.rs',
        'clumsy-compute-macros/src/lib.rs','clumsy-tensor/src/execution.rs',
        'clumsy-compute/src/ops/power.rs',
        'clumsy-gpu-intrinsics/codegen.rs','Cargo.lock']
    report['sources']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('BINARY_BUILD_PASS', target, 'panic_messages='+str(panic_messages), report.get('resources',report.get('vector_add')), flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('targets',nargs='+',choices=['generic','avx2','avx512','native','sm_70','sm_89'])
    p.add_argument('--panic-messages',action='store_true',help='Enable the CUDA panic reporter; keep lean and diagnostic artifacts separate')
    args=p.parse_args()
    for target in args.targets: build(target,args.panic_messages)
