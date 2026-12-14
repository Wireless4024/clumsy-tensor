#!/usr/bin/env python3
"""Compile production narrow FMA and basic operators; emit inspection receipts.
Usage: python3 tools/build-narrow-fma.py generic avx2 avx512 native sm_89
Reference: https://llvm.org/docs/NVPTXUsage.html
"""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
TARGETS=['generic','avx2','avx512','avx512fp16','native','sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a']
def build(target):
    suffix=target;out=ROOT/'target/narrow-fma-foundation'/suffix;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(cmd,name,negative=False,env=None):
        p=subprocess.run(cmd,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(p.stdout);commands.append({'command':cmd,'exit':p.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if bool(p.returncode)!=negative:raise RuntimeError(name+'\n'+p.stdout[-12000:])
        return p.stdout
    base=ROOT/'target/simd-foundation'/suffix
    if (base/'build.json').exists() and not (out/'previous-simd.json').exists():
        (out/'previous-simd.json').write_bytes((base/'build.json').read_bytes())
    if target=='avx512fp16':
        # Compile-only unless the caller separately establishes actual CPU support.
        flags=['-C','opt-level=3','-C','panic=abort','-C','codegen-units=1','-C','target-cpu=x86-64',
            '-C','target-feature=+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512fp16,+f16c,+fma','-Z','verify-llvm-ir']
        env=dict(os.environ,CARGO_TARGET_DIR=str(out/'cargo'),CARGO_ENCODED_RUSTFLAGS='\x1f'.join(flags))
        cargo=['cargo','build','-p','clumsy-compute','--release','--locked','--offline','--no-default-features','--target','x86_64-unknown-linux-gnu','--message-format=json']
        text=run(cargo,'compute.jsonl',env=env)
        artifacts=[json.loads(s) for s in text.splitlines() if s.startswith('{')]
        artifacts=[a for a in artifacts if a.get('reason')=='compiler-artifact'];extern=[]
        for a in artifacts:
            if a['target']['name']=='clumsy_compute':
                for f in a['filenames']:
                    if Path(f).suffix in {'.rlib','.rmeta'}:extern+=['--extern','clumsy_compute='+f]
        for d in sorted({str(Path(f).parent) for a in artifacts for f in a['filenames']}):extern+=['-L','dependency='+d]
        compiler=['rustc','--edition=2024','--target','x86_64-unknown-linux-gnu']+flags+extern
    else:
        run([sys.executable,'tools/build-simd.py',target],'compute.log')
        records=json.loads((base/'commands.json').read_text())
        original=next(c['command'] for c in records if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
        compiler=original[:original.index('--crate-name=simd_kernels')]
    gpu=target.startswith('sm_')
    fixture=['--crate-name=narrow_fma_kernels','--crate-type='+('cdylib' if gpu else 'lib'),str(ROOT/'tools/narrow-fma-kernels.rs')]
    asm=out/('prelink.ptx' if gpu else 'kernels.s')
    run(compiler+fixture+['--emit=llvm-ir='+str(out/'kernels.ll')+',asm='+str(asm)],'compile.log')
    ir=(out/'kernels.ll').read_text()
    report={'target':target,'separate_crates':True,'lto':False,
        'ordinary_ir_calls':[s.strip() for s in ir.splitlines() if not s.lstrip().startswith(';') and re.search(r'\bcall\b',s) and not any(t in s for t in ['llvm.',' asm '])]}
    if gpu:
        run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(out/'kernels.ptx')],'link.log')
        binary='sm_89' if target=='sm_70' else target
        run(['ptxas','-arch='+binary,'-O3','-v',str(out/'kernels.ptx'),'-o',str(out/'kernels.cubin')],'ptxas.log')
        sass=run(['cuobjdump','--dump-sass',str(out/'kernels.cubin')],'kernels.sass')
        resources=run(['cuobjdump','--dump-resource-usage',str(out/'kernels.cubin')],'resources.log')
        pieces=re.split(r'Function : (\w+)',sass);bodies={pieces[i]:pieces[i+1] for i in range(1,len(pieces),2)}
        words={n:re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',b) for n,b in bodies.items()}
        report['resources']={n:{'registers':int(r),'stack':int(s),'local':int(l)} for n,r,s,l in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',resources)}
        report['functions']={n:{'word_hash':hashlib.sha256(''.join(words[n]).encode()).hexdigest(),'slots':len(words[n])//2,
            'fma':[s.strip() for s in b.splitlines() if re.search(r'\b(?:HFMA2|FFMA2?|DFMA)(?:\.|\s)',s)]} for n,b in bodies.items()}
        report['half2_matches_ptx']=words['half2_leaf']==words['half2_control']
        if not report['half2_matches_ptx']:raise RuntimeError('half2 differs from direct PTX; inspect SASS')
        if 'HFMA2' not in bodies['half2_leaf']:raise RuntimeError('native packed half FMA disappeared')
        for n in ['half','half2','bfloat','bfloat2','e4x2','e5x2','e4x4','e5x4']:
            if not all(x in bodies[n] for x in ['LDG.E.128','STG.E.128']):raise RuntimeError('vector access disappeared in '+n)
        for name,ty in [('scale','F8E8M0FNU'),('fp4','F4E2M1FN')]:
            path=out/(name+'.rs');path.write_text('#![no_std]\nuse clumsy_compute::{FusedMulAdd,'+ty+'};\npub fn bad(x:'+ty+'){let _=x.mul_add(x,x);}\n')
            log=run(compiler+['--crate-name=negative_'+name,'--crate-type=lib',str(path),'--emit=metadata','--out-dir',str(out)],name+'.log',True)
            if 'error[E0599]' not in log:raise RuntimeError('unexpected negative failure '+name)
    else:
        text=asm.read_text();report['functions']={}
        for name in [p+str(w) for p in ['half','bfloat','e4_','e5_','pair'] for w in [128,256,512]]:
            resolved=name
            for _ in range(8):
                m=re.search(r'^@'+resolved+r' = [^\n]*alias [^\n]*@(\w+)',ir,re.M)
                if not m:break
                resolved=m[1]
            f=re.search(r'^'+resolved+r':.*?^\.Lfunc_end\d+:',text,re.M|re.S)
            if not f:raise RuntimeError('missing CPU function '+name)
            code=[s.strip() for s in f[0].splitlines() if s.startswith('\t') and not s.strip().startswith(('.','#'))]
            report['functions'][name]={'instructions':len(code),'fma':[s for s in code if 'fmadd' in s],'calls':[s for s in code if re.search(r'\bcallq?\b',s)]}
    files=['clumsy-compute/src/fused.rs','clumsy-compute/src/fused/narrow.rs','clumsy-gpu-intrinsics/codegen.rs','tools/narrow-fma-kernels.rs']
    report['sources']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NARROW_FMA_BUILD_PASS',suffix,'ordinary_ir_calls',len(report['ordinary_ir_calls']),'resources',report.get('resources',report.get('functions')),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('targets',nargs='+',choices=TARGETS);a=p.parse_args()
    for target in a.targets:build(target)
