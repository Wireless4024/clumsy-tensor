#!/usr/bin/env python3
"""Build only the nine decimal controls and native-width probe; no execution.
Usage: python3 tools/build-decimal-cooperative.py cuda --gpu sm_89 --out target/decimal/cuda
       python3 tools/build-decimal-cooperative.py hip --gpu gfx1201 --out target/decimal/hip
The dependency is refreshed on every invocation; unchanged support tests are not rebuilt.
Requires Python 3.11+ (tomllib reads the workspace manifest's patch table).
"""
from pathlib import Path
import argparse,hashlib,json,os,re,runpy,subprocess,time,tomllib
ROOT=Path(__file__).resolve().parents[1]
query_flags=runpy.run_path(str(ROOT/"tools/device_rustflags.py"))["query_flags"]
# The standalone HIP fixture does not inherit the repository's source overrides,
# so the path dependency's workspace crates would otherwise resolve against crates.io.
LOCAL_PATCHES='[patch.crates-io]\n'+''.join(json.dumps(name)+'={'+','.join(json.dumps(key)+'='+json.dumps(str((ROOT/value).resolve()) if key=='path' else value)
    for key,value in settings.items())+'}\n'
    for name,settings in tomllib.loads((ROOT/'Cargo.toml').read_text()).get('patch',{}).get('crates-io',{}).items() if 'path' in settings)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend',choices=('cuda','hip'));p.add_argument('--gpu',required=True)
    p.add_argument('--wave',type=int,choices=(32,64),default=32);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=(ROOT/a.out).resolve()
    if not out.is_relative_to(ROOT/'target'):p.error('--out must be inside this checkout target directory')
    if not re.fullmatch(r'sm_[0-9]+[a-z]?' if a.backend=='cuda' else r'gfx[0-9a-f]+',a.gpu):p.error('invalid GPU target')
    if a.backend=='cuda' and a.wave!=32:p.error('CUDA native groups have 32 lanes')
    out.mkdir(parents=True,exist_ok=True);records=[];env=dict(os.environ)
    env.pop('RUSTFLAGS',None);env.pop('CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS',None)
    env['CARGO_INCREMENTAL']='0'
    def run(command,label):
        started=time.monotonic()
        with (out/label).open('w') as f:result=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        records.append(dict(command=command,exit=result.returncode,seconds=time.monotonic()-started,log=label))
        (out/'commands.json').write_text(json.dumps(dict(flags=flags,commands=records),indent=2)+'\n')
        if result.returncode:raise RuntimeError(label+'\n'+(out/label).read_text()[-12000:])
        return (out/label).read_text()
    expected={'bigint_native_width'}|{'decimal_'+mode+'_'+str(n) for mode in ('scalar','grouped','cooperative') for n in (3,15,33)}
    source=ROOT/'tools/decimal-cooperative-kernels.rs'
    if a.backend=='cuda':
        triple='nvptx64-nvidia-cuda'
        # PTX 8.7 on the installed core, with IR verification; stripping happens only at link.
        flags=query_flags(ROOT,'cuda','--sm',a.gpu,'--ptx','8.7','--core','installed','--debuginfo','0')
        flags+=['-Z','verify-llvm-ir']
        env['CARGO_ENCODED_RUSTFLAGS']='\x1f'.join(flags)
        env['CARGO_TARGET_DIR']=str(ROOT/'target/simd-foundation'/a.gpu/'cargo')
        result=run(['cargo','build','-p','clumsy-compute','--release','--locked','--offline','--target',triple,
            '--no-default-features','--message-format=json'],'cargo.jsonl')
        artifacts=[r for line in result.splitlines() if line.startswith('{') for r in [json.loads(line)] if r.get('reason')=='compiler-artifact']
        libraries=[name for r in artifacts if r['target']['name']=='clumsy_compute' for name in r['filenames'] if Path(name).suffix in ('.rlib','.rmeta')]
        if not libraries or len([name for name in libraries if name.endswith('.rlib')])!=1:raise RuntimeError('expected current compute library')
        compiler=['rustc','--edition=2024','--target',triple]+flags
        for name in libraries:compiler+=['--extern','clumsy_compute='+name]
        for directory in sorted({str(Path(name).parent) for r in artifacts for name in r['filenames']}):compiler+=['-L','dependency='+directory]
        fixture=['--crate-name=decimal_cooperative_kernels','--crate-type=cdylib',str(source)]
        run(compiler+fixture+['--emit=llvm-ir='+str(out/'cooperative.ll')+',asm='+str(out/'prelink.ptx')],'rustc.log')
        run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(out/'cooperative.ptx')],'link.log')
        image=out/'cooperative.cubin'
        run(['ptxas','-arch='+a.gpu,'-O3','-v',str(out/'cooperative.ptx'),'-o',str(image)],'ptxas.log')
        native=run(['cuobjdump','--dump-sass',str(image)],'cooperative.sass')
        metadata=run(['cuobjdump','--dump-resource-usage',str(image)],'resources.log')
        resources={name:dict(registers=int(reg),stack=int(stack),local=int(local)) for name,reg,stack,local in
            re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',metadata)}
        if set(resources)!=expected or any(v['stack'] or v['local'] for v in resources.values()):raise RuntimeError('wrong entries or local/stack storage')
        ir=(out/'cooperative.ll').read_text();ptx=(out/'cooperative.ptx').read_text()
        def diagnostic(name):return 'core9panicking' in name or 'core6option13expect_failed' in name or bool(re.search(r'\b_RNvC[A-Za-z0-9]+_7___rustc17rust_begin_unwind\b',name))
        calls=[name for name in re.findall(r'\bcall\b[^\n]*?@([^\s(]+)',ir) if not name.startswith('llvm.')]
        linked=re.findall(r'^\s*(?:@!?%p\d+\s+)?call(?:\.uni)?\s+([^\s,(]+)',ptx,re.M)
        if any(not diagnostic(name) for name in calls+linked):raise RuntimeError('non-diagnostic helper remains')
        for name in set(linked):
            if '7___rustc17rust_begin_unwind' in name:
                body=re.search(r'^\.func '+re.escape(name)+r'\(.*?^\{(.*?)^\}',ptx,re.M|re.S)
                if not body or re.sub(r'//[^\n]*','',body[1]).strip()!='trap;':raise RuntimeError('unexpected panic handler')
        parts=re.split(r'Function : (\w+)',native)
        functions={parts[i]:dict(calls=parts[i+1].count('CALL'),word_hash=hashlib.sha256(''.join(re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',parts[i+1])).encode()).hexdigest()) for i in range(1,len(parts),2)}
        extra=dict(resources=resources,linked_diagnostic_targets=sorted(set(linked)),native_functions=functions)
    else:
        triple='amdgcn-amd-amdhsa';cache=ROOT/'target/cooperative-amdgpu'/a.gpu/('wave'+str(a.wave))/'cargo'
        fixture=out/'fixture';fixture.mkdir(exist_ok=True)
        (fixture/'Cargo.toml').write_text('\n'.join(['[package]','name="clumsy-decimal-cooperative"','version="0.0.0"','edition="2024"','[workspace]',
            '[lib]','crate-type=["cdylib"]','path='+json.dumps(str(source)),'[dependencies]',
            'clumsy-compute={path='+json.dumps(str(ROOT/'clumsy-compute'))+',default-features=false}','[profile.release]','panic="abort"',LOCAL_PATCHES]))
        # Raw multi-argument fixture: no plugin; compiler and LTO share this wave.
        flags=query_flags(ROOT,'hip','--gpu',a.gpu,'--wave',str(a.wave),'--panic','abort','--link','image')
        env['CARGO_ENCODED_RUSTFLAGS']='\x1f'.join(flags);env.pop('CARGO_TARGET_DIR',None)
        command=['cargo','rustc','--manifest-path',str(fixture/'Cargo.toml'),'--lib','--release','--offline','--no-default-features',
            '--target',triple,'-Zbuild-std=core','--crate-type=cdylib','--message-format=json','--target-dir',str(cache)]
        if (fixture/'Cargo.lock').exists():command.append('--locked')
        result=run(command+['--','--emit=llvm-ir='+str(out/'cooperative.ll')+',link'],'cargo.jsonl')
        artifacts=[name for line in result.splitlines() if line.startswith('{') for r in [json.loads(line)]
            if r.get('reason')=='compiler-artifact' and r['target']['name']=='clumsy_decimal_cooperative' for name in r['filenames'] if name.endswith('.elf')]
        if len(artifacts)!=1:raise RuntimeError('expected one final ELF')
        image=out/'cooperative.hsaco';image.write_bytes(Path(artifacts[0]).read_bytes())
        data=image.read_bytes()
        if data[:4]!=b'\x7fELF' or data[4:6]!=b'\x02\x01' or data[7]!=64:raise RuntimeError('not HSA ELF64')
        metadata=run(['llvm-readobj-23','--file-headers','--dyn-symbols','--notes',str(image)],'code-object.log')
        entries=re.findall(r'^\s+\.symbol:\s+(\w+)\.kd\s*$',metadata,re.M)
        if set(entries)!=expected or re.findall(r'\.wavefront_size:\s+(\d+)',metadata)!=[str(a.wave)]*len(expected):raise RuntimeError('wrong entries/native width')
        if 'EM_AMDGPU' not in metadata or 'amdgcn-amd-amdhsa-unknown-'+a.gpu not in metadata:raise RuntimeError('wrong AMD target')
        native=run(['llvm-objdump-23','--mcpu='+a.gpu,'-d',str(image)],'cooperative.s')
        extra=dict(entries=sorted(entries),resource_metadata='code-object.log',native_disassembly='cooperative.s')
    sources=['tools/decimal-cooperative-kernels.rs','tools/cooperative-decimal.rs','tools/build-decimal-cooperative.py',
        'clumsy-compute/src/dtype/big_decimal.rs','clumsy-compute/src/dtype/big_decimal/arithmetic.rs',
        'clumsy-compute/src/dtype/big_decimal/cooperative.rs','clumsy-compute/src/dtype/big_decimal/scale.rs',
        'clumsy-compute/src/big_integer.rs','clumsy-compute/src/memory.rs','clumsy-compute/src/subgroup/value.rs','clumsy-compute/src/subgroup/slot.rs']
    receipt=dict(backend=a.backend,gpu=a.gpu,wave=a.wave,artifact=str(image.relative_to(ROOT)),sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},**extra)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('DECIMAL_COOPERATIVE_BUILD_PASS',a.backend,a.gpu,'wave',a.wave,'entries',len(expected),receipt['sha256'],flush=True)

if __name__=='__main__':main()
