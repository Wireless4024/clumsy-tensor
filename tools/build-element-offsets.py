#!/usr/bin/env python3
"""Build shared offset mapping and direct controls against actual compute, no LTO.
Usage: python3 tools/build-element-offsets.py generic native sm_70 sm_89
GPU execution is separate: tools/check-element-offsets-cuda.cpp.
"""
from pathlib import Path
import argparse, hashlib, json, re, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
TARGETS=['generic','avx2','avx512','native','sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a']
NAMES=['fixed_offsets','fixed_direct','contiguous_offsets','runtime_offsets32','runtime_offsets64','runtime_add','packet_rows','packet_rows_direct','dtype_table']

def build(target):
    suffix=target;out=ROOT/'target/element-offsets-review'/suffix;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(cmd,name):
        p=subprocess.run(cmd,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(p.stdout);commands.append({'command':cmd,'exit':p.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if p.returncode:raise RuntimeError(name+'\n'+p.stdout[-12000:])
        return p.stdout
    base=ROOT/'target/simd-foundation'/suffix
    if (base/'build.json').exists() and not (out/'previous-simd.json').exists():
        (out/'previous-simd.json').write_bytes((base/'build.json').read_bytes())
    run([sys.executable,'tools/build-simd.py',target],'compute.log')
    records=json.loads((base/'commands.json').read_text())
    cmd=next(c['command'] for c in records if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler=cmd[:cmd.index('--crate-name=simd_kernels')];gpu=target.startswith('sm_')
    fixture=['--crate-name=element_offsets_kernels','--crate-type='+('cdylib' if gpu else 'lib'),str(ROOT/'tools/element-offsets-kernels.rs')]
    assembly=out/('prelink.ptx' if gpu else 'kernels.s')
    run(compiler+fixture+['--emit=llvm-ir='+str(out/'kernels.ll')+',asm='+str(assembly)],'compile.log')
    ir=(out/'kernels.ll').read_text();report={'target':target,'separate_crates':True,'lto':False,'functions':{}}
    resolved={}
    for name in NAMES:
        symbol=name
        for _ in range(5):
            alias=re.search(r'^@'+symbol+r' = [^\n]*alias [^\n]*@(\w+)',ir,re.M)
            if not alias:break
            symbol=alias[1]
        resolved[name]=symbol
        match=re.search(r'^define [^\n]*@'+symbol+r'\([^\n]*\).*?^}',ir,re.M|re.S)
        if not match:raise RuntimeError('missing IR '+name)
        body=match[0]
        report['functions'][name]={'resolved':symbol,'udiv':len(re.findall(r'\budiv\b',body)),
            'urem':len(re.findall(r'\burem\b',body)),'allocas':len(re.findall(r'\balloca\b',body)),
            'ordinary_calls':[s.strip() for s in body.splitlines() if not s.lstrip().startswith(';') and re.search(r'\bcall\b',s) and not any(t in s for t in ['llvm.',' asm '])]}
    for name in ['fixed_offsets','fixed_direct']:
        f=report['functions'][name]
        # NVPTX reconstructs remainder as index - quotient*dimension. The
        # emitted IR still has exactly two shared quotient divisions.
        if f['udiv']!=2 or f['urem']!=(0 if gpu else 2) or f['allocas'] or f['ordinary_calls']:
            raise RuntimeError('fixed three-operand decoder lost its shared two-axis arithmetic: '+str(f))
    f=report['functions']['contiguous_offsets']
    if f['udiv'] or f['urem'] or f['allocas'] or f['ordinary_calls']:raise RuntimeError('contiguous index did not collapse')
    if gpu:
        run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(out/'kernels.ptx')],'link.log')
        binary='sm_89' if target=='sm_70' else target
        run(['ptxas','-arch='+binary,'-O3','-v',str(out/'kernels.ptx'),'-o',str(out/'kernels.cubin')],'ptxas.log')
        sass=run(['cuobjdump','--dump-sass',str(out/'kernels.cubin')],'kernels.sass')
        resources=run(['cuobjdump','--dump-resource-usage',str(out/'kernels.cubin')],'resources.log')
        p=re.split(r'Function : (\w+)',sass);bodies={p[i]:p[i+1] for i in range(1,len(p),2)}
        words={n:re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',b) for n,b in bodies.items()}
        report['resources']={n:{'registers':int(r),'stack':int(s),'local':int(l)} for n,r,s,l in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',resources)}
        if set(report['resources'])!=set(NAMES):raise RuntimeError('missing native kernels')
        if any(v['stack'] or v['local'] for v in report['resources'].values()):raise RuntimeError('GPU temporary storage remains; inspect '+str(out))
        if not all(op in bodies['packet_rows'] for op in ['LDG.E.128','STG.E.128']):raise RuntimeError('pitched row vector IO disappeared')
        report['parity']={'fixed':words['fixed_offsets']==words['fixed_direct'],'packet_rows':words['packet_rows']==words['packet_rows_direct']}
        report['word_hashes']={n:hashlib.sha256(''.join(w).encode()).hexdigest() for n,w in words.items()}
        report['binary_sm']=binary
    else:
        text=assembly.read_text()
        for name,symbol in resolved.items():
            code=re.search(r'^'+symbol+r':.*?^\.Lfunc_end\d+:',text,re.M|re.S)
            if not code:raise RuntimeError('missing CPU '+name)
            report['functions'][name]['asm']=[s.strip() for s in code[0].splitlines() if s.startswith('\t') and not s.strip().startswith(('.','#'))]
        report['parity']={a:report['functions'][a]['asm']==report['functions'][b]['asm'] for a,b in [('fixed_offsets','fixed_direct'),('packet_rows','packet_rows_direct')]}
    sources=['clumsy-compute/src/element/offset.rs','clumsy-compute/src/element.rs','clumsy-compute/src/dtype.rs',
        'clumsy-compute/tests/common/element_offsets.rs','tools/element-offsets-kernels.rs']
    report['sources']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ELEMENT_OFFSETS_BUILD_PASS',suffix,report['parity'],'fixed_division_pairs=2',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('targets',nargs='+',choices=TARGETS);args=p.parse_args()
    for target in args.targets:build(target)
