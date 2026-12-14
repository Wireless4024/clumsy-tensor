#!/usr/bin/env python3
"""Compare indexing and built-in packets with target-specific controls, without LTO.
Usage: python3 tools/check-raw-indexing.py generic sm_89
Hardware gates: python3 tools/check-raw-indexing.py --arithmetic-only sm_70 sm_80 sm_89 sm_90
Uses the existing build-simd.py compiler/dependency discovery. Generated code,
commands, native resources and comparisons stay in target/raw-indexing-codegen/.
"""
from pathlib import Path
import argparse, hashlib, json, re, subprocess, sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
PAIRS=[('index_copy_chained','index_copy_raw'),('index_dot_chained','index_dot_raw'),
       ('index_dot_hoisted','index_dot_raw'),('arithmetic_half_packed','arithmetic_half_direct'),
       ('arithmetic_fp8_packed','arithmetic_fp8_direct'),('arithmetic_fp8e5_packed','arithmetic_fp8e5_direct'),
       ('arithmetic_bfloat_packed','arithmetic_bfloat_scalar'),('arithmetic_half_div_packed','arithmetic_half_div_scalar'),
       ('arithmetic_fp8_div_packed','arithmetic_fp8_div_direct')]
GPU_TARGETS=('sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a')

def build(target, arithmetic_only=False):
    assert target in ('generic','avx2','native',*GPU_TARGETS)
    out=ROOT/'target/raw-indexing-codegen'/target;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(cmd,name):
        with (out/name).open('w') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        commands.append({'command':cmd,'exit':result.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if result.returncode:raise RuntimeError((out/name).read_text()[-10000:])
    run([sys.executable,'tools/build-simd.py',target],'compute.log')
    base=ROOT/'target/simd-foundation'/target
    records=json.loads((base/'commands.json').read_text())
    command=next(r['command'] for r in records if '--crate-name=simd_kernels' in r['command'])
    compiler=command[:command.index('--crate-name=simd_kernels')]
    gpu=target.startswith('sm_');asm=out/('kernels.ptx' if gpu else 'kernels.s')
    run(compiler+['--print','cfg'],'cfg.log')
    cfg=(out/'cfg.log').read_text().splitlines()
    half=gpu and 'target_feature="sm_70"' in cfg
    fp8=half and 'target_feature="sm_89"' in cfg
    # Independently choose controls for the actual compilation, not all CUDA.
    # BF16 arithmetic and half division stay scalar-backed on every GPU.
    pairs=[]
    for a,b in PAIRS:
        if arithmetic_only and not a.startswith('arithmetic_'): continue
        enabled=half if a=='arithmetic_half_packed' else fp8 if a.startswith('arithmetic_fp8') else False
        pairs.append((a,b if enabled or not a.startswith('arithmetic_') else a.replace('_packed','_scalar')))
    names=sorted(set(n for pair in pairs for n in pair))
    fixture=['--crate-name=raw_indexing_kernels','--crate-type='+('cdylib' if gpu else 'lib'),str(ROOT/'tools/raw-indexing-kernels.rs')]
    run(compiler+fixture+['--emit=llvm-ir='+str(out/'kernels.ll')+',asm='+str(asm)],'compile.log')
    ir=(out/'kernels.ll').read_text();report={'target':target,'lto':False,'arithmetic_only':arithmetic_only,
        'native_half_pairs':half,'native_fp8_pairs':fp8,'functions':{}}
    resolved={}
    for name in names:
        symbol=name
        for _ in range(8):
            alias=re.search(r'^@'+symbol+r' = [^\n]*alias [^\n]*@(\w+)',ir,re.M)
            if not alias:break
            symbol=alias[1]
        resolved[name]=symbol
        body=re.search(r'^define [^\n]*@'+symbol+r'\([^\n]*\).*?^}',ir,re.M|re.S)
        if not body:raise RuntimeError('missing IR '+name)
        calls=[line.strip() for line in body[0].splitlines() if re.search(r'\bcall\b',line) and not any(k in line for k in ['llvm.',' asm ',';'])]
        report['functions'][name]={'resolved':symbol,'allocas':body[0].count('alloca '),'ordinary_calls':calls}
    words={}
    if gpu:
        run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(asm)],'link.log')
        # Match build-simd.py's explicit assembly target. SM70 compilation can
        # be inspected on a newer ISA when the toolkit no longer assembles SM70.
        binary_sm=json.loads((base/'build.json').read_text())['binary_sm']
        report['binary_sm']=binary_sm
        run(['ptxas','-arch='+binary_sm,'-O3','-v',str(asm),'-o',str(out/'kernels.cubin')],'ptxas.log')
        run(['cuobjdump','--dump-sass',str(out/'kernels.cubin')],'kernels.sass')
        run(['cuobjdump','--dump-resource-usage',str(out/'kernels.cubin')],'resources.log')
        sass=(out/'kernels.sass').read_text();parts=re.split(r'Function : (\w+)',sass)
        words={parts[i]:re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',parts[i+1]) for i in range(1,len(parts),2)}
        report['resources']={n:{'registers':int(r),'stack':int(s),'local':int(l)} for n,r,s,l in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',(out/'resources.log').read_text())}
        report['instructions']={parts[i]:[line.strip() for line in parts[i+1].splitlines() if ';' in line] for i in range(1,len(parts),2)}
    else:
        text=asm.read_text()
        block_offsets={}
        for name,symbol in resolved.items():
            body=re.search(r'^'+symbol+r':.*?^\.Lfunc_end\d+:',text,re.M|re.S)
            if not body:raise RuntimeError('missing CPU assembly '+name)
            # LLVM's function serial changes local-label names, not instructions.
            # Preserve block IDs and label positions, so normalization cannot
            # hide a changed jump target or differently positioned basic block.
            canonical=lambda line:re.sub(r'\.LBB\d+_', '.LBB_', line)
            words[name]=[];block_offsets[name]={}
            for line in body[0].splitlines():
                if re.fullmatch(r'\.LBB\d+_\d+:',line):
                    block_offsets[name][canonical(line)]=len(words[name])
                elif line.startswith('\t') and not line.strip().startswith(('.','#')):
                    words[name].append(canonical(line.strip()))
        report['instructions']=words
        report['block_offsets']=block_offsets
    report['controls']=dict(pairs)
    report['identical']={a:words[a]==words[b] for a,b in pairs}
    if not gpu:
        report['identical']={a:equal and block_offsets[a]==block_offsets[dict(pairs)[a]]
            for a,equal in report['identical'].items()}
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'clumsy-compute/src/lib.rs',ROOT/'clumsy-compute/src/ops.rs',ROOT/'clumsy-compute/src/raw_tensor.rs',ROOT/'clumsy-compute/src/raw_tensor/indexing.rs',ROOT/'clumsy-compute/src/ops/packed.rs',ROOT/'clumsy-compute/tests/common/raw_indexing_kernels.rs',ROOT/'clumsy-compute/src/conversion_native.rs',ROOT/'clumsy-compute/src/fused/narrow.rs',Path(__file__).resolve()]}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CODEGEN',target,report['identical'],flush=True)
    # Cold division checks and CPU software-float helpers also exist in the
    # controls. Reject extra call targets/counts, not the controls themselves.
    calls=lambda name:Counter(re.search(r'@([^ (]+)',line)[1] for line in report['functions'][name]['ordinary_calls'])
    for a,b in pairs:
        if calls(a)!=calls(b):raise RuntimeError('additional outlined calls: '+a)
        if report['functions'][a]['allocas']>report['functions'][b]['allocas']:
            raise RuntimeError('additional addressable temporary: '+a)
    if gpu:
        # Unselected negative controls may intentionally retain software arrays
        # (FP8 scalar division does); gate the candidates and selected controls.
        if not arithmetic_only and any(report['resources'][n]['stack'] or report['resources'][n]['local'] for n in names):
            raise RuntimeError('unexpected local storage')
        for a,b in pairs:
            if len(report['instructions'][a])>len(report['instructions'][b]) or report['resources'][a]['registers']>report['resources'][b]['registers']:
                raise RuntimeError('indexing/adapter resource regression: '+a)
            if any(report['resources'][a][k]>report['resources'][b][k] for k in ['stack','local']):
                raise RuntimeError('additional fallback storage: '+a)
        # Fully chained dot can use different registers/scheduling despite equal
        # instruction/resource counts. Do not call that byte-identical.
        for a,b in pairs:
            if a!='index_dot_chained' and not report['identical'][a]:
                raise RuntimeError('expected exact GPU control parity: '+a)
    else:
        for a,b in pairs:
            if a.startswith('arithmetic_') and not report['identical'][a]:
                raise RuntimeError('CPU built-in packet differs from scalar-default control: '+a)
    print('CODEGEN_CHECK_PASS',target,'exact comparisons above; call/storage checks passed',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arithmetic-only',action='store_true',help='Check hardware-specific packet bodies against scalar/packed controls')
    parser.add_argument('targets',nargs='*',choices=('generic','avx2','native',*GPU_TARGETS))
    args=parser.parse_args()
    for target in args.targets or ['generic','sm_89']:build(target,args.arithmetic_only)
