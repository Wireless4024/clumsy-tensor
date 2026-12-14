#!/usr/bin/env python3
"""Build actual scalar/default operators and inspect CPU or GPU instructions.
Usage: python3 tools/build-operators.py generic avx2 avx512 sm_89
Separate common crate and consumer, no LTO; GPU execution is a separate checker.
"""
from pathlib import Path
import argparse, hashlib, json, re, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
TARGETS=['generic','avx2','avx512','native','sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a']

def build(target):
    suffix=target;out=ROOT/'target/operators-foundation'/suffix;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(command,name,negative=False):
        p=subprocess.run(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(p.stdout);commands.append({'command':command,'exit':p.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if bool(p.returncode)!=negative:raise RuntimeError(name+'\n'+p.stdout[-10000:])
        return p.stdout
    run([sys.executable,'tools/build-simd.py',target],'compute.log')
    records=json.loads((ROOT/'target/simd-foundation'/suffix/'commands.json').read_text())
    cmd=next(c['command'] for c in records if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler=cmd[:cmd.index('--crate-name=simd_kernels')];gpu=target.startswith('sm_')
    fixture=['--crate-name=operator_kernels','--crate-type='+('cdylib' if gpu else 'lib'),str(ROOT/'tools/operators-kernels.rs')]
    asm=out/('prelink.ptx' if gpu else 'kernels.s')
    run(compiler+fixture+['--emit=llvm-ir='+str(out/'kernels.ll')+',asm='+str(asm)],'compile.log')
    ir=(out/'kernels.ll').read_text();report={'target':target,'separate_crates':True,'lto':False}
    report['ordinary_ir_calls']=[line.strip() for line in ir.splitlines() if not line.lstrip().startswith(';') and re.search(r'\bcall\b',line) and not any(s in line for s in ['llvm.',' asm '])]
    if gpu:
        run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(out/'kernels.ptx')],'link.log')
        binary='sm_89' if target=='sm_70' else target
        run(['ptxas','-arch='+binary,'-O3','-v',str(out/'kernels.ptx'),'-o',str(out/'kernels.cubin')],'ptxas.log')
        sass=run(['cuobjdump','--dump-sass',str(out/'kernels.cubin')],'kernels.sass')
        resources=run(['cuobjdump','--dump-resource-usage',str(out/'kernels.cubin')],'resources.log')
        pieces=re.split(r'Function : (\w+)',sass);funcs={pieces[i]:pieces[i+1] for i in range(1,len(pieces),2)}
        report['resources']={n:{'registers':int(r),'stack':int(s),'local':int(l)} for n,r,s,l in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',resources)}
        report['functions']={n:{'word_hash':hashlib.sha256(''.join(re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',body)).encode()).hexdigest(),
            'arithmetic':[line.strip() for line in body.splitlines() if re.search(r'\b(?:FADD2?|FFMA2?|DFMA|HADD2|LDG|STG|CALL)(?:\.|\s)',line)]} for n,body in funcs.items()}
        for name,op,count in [('add_f32','FADD',4),('fma_f32','FFMA',4),('fma_f64','DFMA',2),('half_override','HADD2',4)]:
            scalar=len(re.findall(r'\b'+op+r'\b',funcs[name]))
            # SM100+ can combine two FP32 lanes into FADD2/FFMA2. Count the
            # actual work rather than require the older SM89 instruction spelling.
            # https://docs.nvidia.com/cuda/cuda-binary-utilities/#blackwell-and-rubin-instruction-set
            pairs=len(re.findall(r'\b'+op+r'2\b',funcs[name])) if op in {'FADD','FFMA'} and target in {'sm_100a','sm_120a'} else 0
            if scalar+2*pairs<count:raise RuntimeError('lost arithmetic '+name)
            if not all(x in funcs[name] for x in ['LDG.E.128','STG.E.128']):raise RuntimeError('lost vector memory '+name)
            if report['resources'][name]['stack'] or report['resources'][name]['local']:raise RuntimeError('unexpected temporary storage '+name)
        for method in ['vector256','vector512']:
            p=out/(method+'.rs');p.write_text('#![no_std]\nuse clumsy_compute::ops::{Add,BinaryOp};\npub fn bad(){let _=Add.'+method+'(todo!(),todo!());}\n')
            log=run(compiler+['--crate-name=negative_'+method,'--crate-type=lib',str(p),'--out-dir',str(out),'--emit=metadata'],'negative-'+method+'.log',True)
            if 'error[E0599]' not in log:raise RuntimeError('wrong negative diagnostic')
        report['gpu_wide_methods_rejected']=True
    else:
        text=asm.read_text();report['functions']={};report['parity']={}
        for name in [p+str(w) for p in ['add','direct_add','fma','direct_fma'] for w in [128,256,512]]+['run_add','run_add31','run_fma']:
            resolved=name
            for _ in range(4):
                m=re.search(r'^@'+re.escape(resolved)+r' = [^\n]*alias [^\n]*@([\w]+)',ir,re.M)
                if not m:break
                resolved=m[1]
            code=re.search(r'^'+re.escape(resolved)+r':.*?^\.Lfunc_end\d+:',text,re.M|re.S)
            if not code:raise RuntimeError('missing CPU symbol '+name)
            instructions=[s.strip() for s in code[0].splitlines() if s.startswith('\t') and not s.strip().startswith(('.','#'))]
            report['functions'][name]={'resolved':resolved,'instructions':instructions}
        for p in ['add','fma']:
            for w in [128,256,512]:
                name=p+str(w);report['parity'][name]=report['functions'][name]['instructions']==report['functions']['direct_'+name]['instructions']
        # Explicitly retain mismatches for review rather than assert them away.
    source_paths=['clumsy-compute/src/ops.rs','clumsy-compute/src/raw_tensor.rs','clumsy-compute/src/raw_tensor/mapping.rs','clumsy-compute/src/fused.rs',
        'clumsy-compute/src/simd/element.rs','clumsy-compute/src/swar.rs','tools/operators-kernels.rs']
    report['sources']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('OPERATORS_BUILD_PASS',suffix,'parity='+str(report.get('parity')),'resources='+str(report.get('resources')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('targets',nargs='+',choices=TARGETS);a=p.parse_args()
    for t in a.targets:build(t)
