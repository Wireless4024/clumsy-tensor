#!/usr/bin/env python3
"""Build production Memory GPU consumers and inspect transfer lowering.
Usage: python3 tools/build-memory.py sm_89
No GPU execution; run check-memory-cuda and check-memory-copy-cuda separately.
"""
from pathlib import Path
import hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main(target):
    if target not in {'sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a'}:
        raise ValueError('unsupported target')
    out=ROOT/'target/memory-foundation'/target;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(command,name,negative=False):
        result=subprocess.run(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(result.stdout)
        commands.append({'command':command,'exit':result.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if (result.returncode!=0)!=negative: raise RuntimeError(result.stdout)
        return result.stdout
    run([sys.executable,'tools/build-simd.py',target],'common-build.log')
    base=ROOT/'target/simd-foundation'/target
    old=json.loads((base/'commands.json').read_text())
    original=next(c['command'] for c in old if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler=original[:original.index('--crate-name=simd_kernels')]
    # Compute's memory helpers inline at device link, not in the crate's IR.
    run(compiler+['--crate-name=memory_kernels','--crate-type=cdylib',str(ROOT/'tools/memory-kernels.rs'),
        '--emit=link','-o',str(out/'memory.ptx')],'rustc.log')
    binary='sm_89' if target=='sm_70' else target
    run(['ptxas','-arch='+binary,'-O3','-v',str(out/'memory.ptx'),'-o',str(out/'memory.cubin')],'ptxas.log')
    sass=run(['cuobjdump','--dump-sass',str(out/'memory.cubin')],'memory.sass')
    resources=run(['cuobjdump','--dump-resource-usage',str(out/'memory.cubin')],'resources.log')
    parts=re.split(r'Function : (\w+)',sass)
    functions={parts[i]:parts[i+1] for i in range(1,len(parts),2)}
    usage={name:{'registers':int(reg),'stack':int(stack),'local':int(local)}
        for name,reg,stack,local in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',resources)}
    report={}
    ptx=(out/'memory.ptx').read_text()
    pointer=re.search(r'\.entry native_pointer_memory\(.*?^\}',ptx,re.M|re.S)
    if not pointer:raise RuntimeError('native pointer fixture missing')
    # LLVM may specialize kernel parameter IO; the Memory assembly must not assert global space.
    pointer_asm=''.join(re.findall(r'// begin inline asm(.*?)// end inline asm',pointer[0],re.S))
    if 'cp.async.' in pointer[0] or 'cvta.to.global' in pointer_asm:
        raise RuntimeError('native pointer fixture incorrectly assumes global source space')
    native_async=bool(re.search(r'^\s*cp\.async\.',ptx,re.M))
    if native_async != (target!='sm_70'):
        raise RuntimeError('unexpected native versus blocking copy selection')
    for name in ['copy_prefix','copy_stages']:
        if name not in functions:raise RuntimeError('portable copy entry missing: '+name)
    for name,text in functions.items():
        if not name.startswith('width_'):continue
        body=re.search(r'\.entry '+name+r'\(.*?^}',ptx,re.M|re.S)
        if not body:raise RuntimeError('missing '+name)
        if re.search(r'^\s*(?:@!?%p\d+\s+)?(?:bra|brx|call|\.local)\b',body[0],re.M):
            raise RuntimeError('size dispatch/call/storage remains in '+name)
        loads=re.findall(r'\b(LDS(?:\.[A-Z0-9]+)*)\s',text)
        stores=re.findall(r'\b(STS(?:\.[A-Z0-9]+)*)\s',text)
        if len(loads)!=2 or len(stores)!=2 or usage[name]['stack'] or usage[name]['local']:
            raise RuntimeError('unexpected transfer/resource lowering '+name)
        report[name]={'loads':loads,'stores':stores,'resources':usage[name]}
    if len(report)!=12:raise RuntimeError('missing width fixture')
    prefix='#![no_std]\nuse clumsy_compute::memory::{Memory,Global,SharedMemory};\n'
    negatives={
        'width_load':'pub unsafe fn bad(a:u32) {let m=unsafe {SharedMemory::<u8>::__from_shared(a)};let _: [u8;3]=unsafe {m.load()};}',
        'width_store':'pub unsafe fn bad(a:u32) {let m=unsafe {SharedMemory::<u8>::__from_shared(a)};unsafe {m.store([0u8;3]);}}',
        'readonly':'pub unsafe fn bad(p:*const u32) {unsafe {Global::from(p).store(1u32);}}',
        'readonly_atomic':'pub unsafe fn bad(p:*const u32) {unsafe {Global::from(p).atomic_rmw(clumsy_compute::memory::AtomicOp::Add,1u32,core::sync::atomic::Ordering::Relaxed,clumsy_compute::memory::Scope::Device);}}',
        'raw_packet':'pub unsafe fn bad(p:*const u32) {unsafe {clumsy_compute::Simd128::load(p);}}',
        'readonly_shared':'pub unsafe fn bad(a:u32) {let m=unsafe {SharedMemory::<u8>::__from_shared(a)}.read_only();unsafe {m.store(1u32);}}',
        'readonly_destination':'pub unsafe fn bad(p:*const u8,a:u32) {let m=unsafe {SharedMemory::<u8>::__from_shared(a)}.read_only();unsafe {Global::from(p).cp_async(&m,16);}}',
        'readonly_escape':'pub fn bad(p:*const u8) {let _=Global::from(p).as_mut_ptr();}',
        'upgrade_requires_unsafe':'pub fn bad(p:*const u8) {let _=Global::from(p).read_write();}',
    }
    for name,body in negatives.items():
        path=out/(name+'.rs');path.write_text(prefix+'#[unsafe(no_mangle)]\n'+body+'\n')
        log=run(compiler+['--crate-name=negative_'+name,'--crate-type=lib',str(path),'--emit=llvm-ir='+str(out/(name+'.ll'))],name+'.log',True)
        expected='E0080' if name.startswith('width_') else 'E0308' if name=='raw_packet' else 'E0133' if name=='upgrade_requires_unsafe' else 'E0277'
        if expected not in log:raise RuntimeError('negative failed for unexpected reason: '+name+'\n'+log)
    result={'target':target,'binary_sm':binary,'widths':report,'resources':usage,'negative_tests':len(negatives),'native_async':native_async,
        'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'clumsy-compute/src/memory.rs',ROOT/'clumsy-compute/src/simd.rs',
             ROOT/'tools/memory-kernels.rs',*sorted((ROOT/'clumsy-compute/src/memory').glob('*.rs'))]}}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MEMORY_BUILD_PASS',target,'representations',len(report),'negative_tests',len(negatives))
    for name,u in usage.items():
        if name.startswith('copy_'):print(name,u)

if __name__=='__main__':
    for target in sys.argv[1:] or ['sm_89']:main(target)
