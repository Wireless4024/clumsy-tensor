#!/usr/bin/env python3
"""Build the Memory atomic/unaligned GPU fixture and inspect its lowering.
Usage: python3 tools/build-atomics.py sm_89
No GPU execution; run check-atomics-cuda on the produced cubin separately.
"""
from pathlib import Path
import hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main(target):
    if target not in {'sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a'}:
        raise ValueError('unsupported target')
    out=ROOT/'target/memory-atomics'/target;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(command,name):
        result=subprocess.run(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(result.stdout)
        commands.append({'command':command,'exit':result.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if result.returncode!=0: raise RuntimeError(result.stdout)
        return result.stdout
    run([sys.executable,'tools/build-simd.py',target],'common-build.log')
    base=ROOT/'target/simd-foundation'/target
    old=json.loads((base/'commands.json').read_text())
    original=next(c['command'] for c in old if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler=original[:original.index('--crate-name=simd_kernels')]
    # The inherited command links like build-simd.py's device build, so the
    # PTX includes Compute's device helpers.
    run(compiler+['--crate-name=atomics_kernels','--crate-type=cdylib',str(ROOT/'tools/atomics-kernels.rs'),
        '--emit=llvm-ir='+str(out/'atomics.ll')+',link','-o',str(out/'atomics.ptx')],'rustc.log')
    binary='sm_89' if target=='sm_70' else target
    run(['ptxas','-arch='+binary,'-O3','-v',str(out/'atomics.ptx'),'-o',str(out/'atomics.cubin')],'ptxas.log')
    resources=run(['cuobjdump','--dump-resource-usage',str(out/'atomics.cubin')],'resources.log')
    usage={name:{'registers':int(reg),'stack':int(stack),'shared':int(shared),'local':int(local)}
        for name,reg,stack,shared,local in re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',resources)}
    ptx=(out/'atomics.ptx').read_text()
    entries=['rmw_u32','rmw_u64','rmw_i32','rmw_i64','rmw_f32','rmw_f64','subnormal_f32','cas_u32','cas_u64','load_store',
        'handoff','shared_atomics','shared_scoped','unaligned_global','unaligned_shared']
    for name in entries:
        if name not in usage:raise RuntimeError('fixture entry missing: '+name)
        if usage[name]['local'] or usage[name]['stack']:raise RuntimeError('unexpected local storage in '+name+': '+str(usage[name]))
    # Every scope/order form of the global and shared state spaces reaches
    # the assembler through the runtime selectors.
    forms={}
    for scope in ['cta','gpu','sys']:
        for sem in ['relaxed','acquire','release','acq_rel']:
            for space in ['.global','.shared']:
                forms['atom.%s.%s%s.add.u32'%(sem,scope,space)]=len(re.findall(r'atom\.%s\.%s%s\.add\.u32'%(sem,scope,re.escape(space)),ptx))
        forms['fence.sc.'+scope]=ptx.count('fence.sc.%s;'%scope);forms['fence.acq_rel.'+scope]=ptx.count('fence.acq_rel.%s;'%scope)
        for space in ['global','shared']:
            forms['ld.acquire.%s.%s.b32'%(scope,space)]=ptx.count('ld.acquire.%s.%s.b32'%(scope,space))
            forms['ld.relaxed.%s.%s.b32'%(scope,space)]=ptx.count('ld.relaxed.%s.%s.b32'%(scope,space))
            forms['st.release.%s.%s.b32'%(scope,space)]=ptx.count('st.release.%s.%s.b32'%(scope,space))
            forms['st.relaxed.%s.%s.b32'%(scope,space)]=ptx.count('st.relaxed.%s.%s.b32'%(scope,space))
            forms['atom.acq_rel.%s.%s.cas.b32'%(scope,space)]=ptx.count('atom.acq_rel.%s.%s.cas.b32'%(scope,space))
            # SeqCst is a fence.sc at the scope directly before the acquire
            # (load, read-modify-write) or release (store) form.
            for name,form in [('rmw','atom.acquire'),('load','ld.acquire'),('store','st.release')]:
                forms['seq_cst.%s.%s.%s'%(name,scope,space)]=len(re.findall(r'fence\.sc\.%s;\s*%s\.%s\.%s\.'%(scope,re.escape(form),scope,space),ptx))
    missing=[name for name,count in forms.items() if count==0]
    if missing:raise RuntimeError('instruction forms absent from PTX: '+str(missing))
    # Byte-exact transfers are b8 accesses; spanning loads fold into prmt byte funnels.
    required=['atom.acq_rel.gpu.global.cas.b32','atom.acq_rel.gpu.global.cas.b64','atom.relaxed.cta.shared.cas.b64','atom.relaxed.gpu.global.add.f32',
        'atom.relaxed.gpu.global.add.f64','atom.relaxed.gpu.global.min.s32','atom.relaxed.gpu.global.max.s64','atom.relaxed.cta.shared.add.u64',
        'atom.relaxed.cta.shared.add.u32','atom.acq_rel.cta.shared.max.u32','atom.relaxed.cta.shared.exch.b32','ld.relaxed.cta.shared.b64',
        'atom.relaxed.sys.shared.add.f32','atom.acq_rel.gpu.shared.min.s32',
        'ld.global.b8','st.global.b8','ld.shared.b8','st.shared.b8','prmt.b32.f4e']
    absent=[form for form in required if form not in ptx]
    if absent:raise RuntimeError('required instruction forms absent from PTX: '+str(absent))
    if re.search(r'^\s*(?:@!?%p\d+\s+)?call(?:\.|\s)',ptx,re.M):raise RuntimeError('PTX call remains')
    result={'target':target,'binary_sm':binary,'resources':usage,'forms':forms,'required':required,
        'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'clumsy-compute/src/memory.rs',ROOT/'tools/atomics-kernels.rs',ROOT/'tools/check-atomics.h',
             ROOT/'clumsy-compute/build.rs',*sorted((ROOT/'clumsy-compute/build').rglob('*.rs')),
             *sorted((ROOT/'clumsy-compute/src/memory').rglob('*.rs'))]}}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ATOMICS_BUILD_PASS',target,'entries',len(entries),'forms',len(forms))
    for name in entries:print(name,usage[name])

if __name__=='__main__':
    for target in sys.argv[1:] or ['sm_89']:main(target)
