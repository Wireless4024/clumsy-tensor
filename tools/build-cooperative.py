#!/usr/bin/env python3
"""Compile subgroup/tile/staged and integer fixtures and inspect PTX/SASS. No execution.
Usage: python3 tools/build-cooperative.py sm_70 sm_89
The check-cooperative-cuda program performs separate runtime/oracle checks.
Decimal controls have their own image and codegen gates in build-decimal-cooperative.py.
"""
from pathlib import Path
import hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def checked_linked_calls(ptx, diagnostic):
    targets=[]
    for call in re.finditer(r'^[ \t]*(?:@!?%p\d+\s+)?call(?:\.uni)?\s+',ptx,re.M):
        # PTX puts the optional return parameter list before the callee.
        target=re.match(r'(?:\([^)]*\)\s*,\s*)?([^\s,();]+)',ptx[call.end():])
        if not target or not diagnostic(target[1]):
            raise RuntimeError('unexpected linked PTX call: '+ptx[call.start():].split(';',1)[0].strip())
        targets.append(target[1])
    return targets

def build(target):
    if target not in {'sm_70','sm_80','sm_89','sm_90','sm_100a','sm_120a'}:raise ValueError(target)
    out=ROOT/'target/cooperative-cuda'/target;out.mkdir(parents=True,exist_ok=True)
    commands=[]
    def run(cmd,name,negative=False):
        p=subprocess.run(cmd,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(p.stdout);commands.append({'command':cmd,'exit':p.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if bool(p.returncode)!=negative:raise RuntimeError(name+'\n'+p.stdout[-12000:])
        return p.stdout
    run([sys.executable,'tools/build-simd.py',target],'compute-build.log')
    simd=ROOT/'target/simd-foundation'/target
    records=json.loads((simd/'commands.json').read_text())
    original=next(c['command'] for c in records if c['command'][0]=='rustc' and '--crate-name=simd_kernels' in c['command'])
    compiler=original[:original.index('--crate-name=simd_kernels')]
    # Runtime shape diagnostics call core panic helpers. Request the normal
    # device link instead of feeding pre-link assembly with unresolved helpers
    # to ptxas. Preserve that IR/assembly separately for diagnosis.
    fixture=['--crate-name=cooperative_kernels','--crate-type=cdylib',str(ROOT/'tools/cooperative-kernels.rs')]
    run(compiler+fixture+['--emit=llvm-ir='+str(out/'cooperative.ll')+',asm='+str(out/'prelink.ptx')],'rustc.log')
    run(compiler+fixture+['--emit=link','-C','strip=debuginfo','-o',str(out/'cooperative.ptx')],'link.log')
    binary='sm_89' if target=='sm_70' else target
    run(['ptxas','-arch='+binary,'-O3','-v',str(out/'cooperative.ptx'),'-o',str(out/'cooperative.cubin')],'ptxas.log')
    sass=run(['cuobjdump','--dump-sass',str(out/'cooperative.cubin')],'cooperative.sass')
    resources=run(['cuobjdump','--dump-resource-usage',str(out/'cooperative.cubin')],'resources.log')
    usage={name:{'registers':int(reg),'stack':int(stack),'local':int(local)} for name,reg,stack,local in
        re.findall(r'Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)',resources)}
    parts=re.split(r'Function : (\w+)',sass);functions={parts[i]:parts[i+1] for i in range(1,len(parts),2)}
    words={name:re.findall(r'/\*\s*(0x[0-9a-f]{16})\s*\*/',s) for name,s in functions.items()}
    ir=(out/'cooperative.ll').read_text();ptx=(out/'cooperative.ptx').read_text()
    calls=[line.strip() for line in ir.splitlines() if not line.lstrip().startswith(';') and re.search(r'\bcall\b',line) and not any(x in line for x in ['llvm.',' asm '])]
    report={'target':target,'binary':binary,'prelink_calls':calls,'resources':usage,
        'parity':{name:words[name+'_port' if name=='shuffle' else name+'_tile']==words[name+'_direct'] for name in ['shuffle','copy_fixed','copy_runtime']},
        'functions':{name:{'word_hash':hashlib.sha256(''.join(words[name]).encode()).hexdigest(),'slots':len(words[name])//2} for name in words}}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    def diagnostic(name):
        return 'core9panicking' in name or 'core6option13expect_failed' in name or bool(re.search(r'\b_RNvC[A-Za-z0-9]+_7___rustc17rust_begin_unwind\b',name))
    # Pre-link IR can call functions defined by Compute's device bitcode. They
    # must disappear at link; an undeclared or indirect helper is not exempt.
    definitions=set(json.loads((simd/'build.json').read_text())['device_library_symbols'])
    for call in calls:
        callee=re.search(r'\bcall\b[^@%]*@([^\s(]+)\(',call)
        if not (callee and (diagnostic(callee[1]) or callee[1] in definitions)):
            raise RuntimeError('unexpected pre-link call: '+call)
    linked_calls=checked_linked_calls(ptx,diagnostic)
    # Current nightly gives the panic lang item a v0 ___rustc symbol. Admit only
    # its observed trap body, without relaxing checks for ordinary helper calls.
    for name in set(linked_calls):
        if '7___rustc17rust_begin_unwind' in name:
            body=re.search(r'^\.func '+re.escape(name)+r'\(.*?^\{(.*?)^\}',ptx,re.M|re.S)
            if not body or re.sub(r'//[^\n]*','',body[1]).strip()!='trap;':raise RuntimeError('unexpected panic handler body')
    # Keep runtime shape diagnostics. Native ptxas can additionally outline
    # repeated machine sequences even where PTX contains no function call.
    report['linked_diagnostic_targets']=sorted(set(linked_calls))
    report['native_calls']={name:sum('CALL' in line for line in body.splitlines()) for name,body in functions.items()}
    if any(v['stack'] or v['local'] for v in usage.values()):raise RuntimeError('local/stack storage remains; inspect '+str(out))
    if target=='sm_70' and 'cp.async' in ptx:raise RuntimeError('native async instruction escaped SM80 gate')
    if target!='sm_70' and 'cp.async' not in ptx:raise RuntimeError('native async copy disappeared')
    if 'shfl.sync.' not in ptx or 'ld.shared.' not in ptx:raise RuntimeError('missing native warp/shared operations')
    fixed=re.search(r'^define [^\n]*@copy_fixed_tile\([^\n]*\).*?^}',ir,re.M|re.S)
    if not fixed or len(re.findall(r'\bcall\b[^\n]*@llvm\.nvvm\.barrier\.cta\.sync\.aligned\.all',fixed[0]))!=2:
        raise RuntimeError('CTA barrier lost its convergent intrinsic or was duplicated')
    report['fixed_copy_convergent_barriers']=2
    negatives={
        'stage_zero':'CpAsync::staged::<0>(1,|_,_|{},|_,_|{});',
        'stage_four':'CpAsync::staged::<4>(1,|_,_|{},|_,_|{});',
        'subgroup_width':'subgroup::shuffle::<3,_>(u32::MAX,7u32,0);',
        'nvidia_wave64':'let _=core::mem::size_of::<SubgroupValue<u32,64>>();',
        'tile_width':'const BAD:TiledCopy<u8,4,3>=TiledCopy::new([1,12]);let _=BAD;',
        'float_reduce':'let _=SubgroupValue::<_,32>::splat(1f32).reduce_add(SubgroupValue::<_,32>::splat(u32::MAX));',
        'pointer_shuffle':'let _=subgroup::shuffle::<32,_>(u32::MAX,&7u32,0);',
        'readonly_copy':'TiledCopy::<u8,4,16>::new([1,16]).copy(&Global::from(p),Layout::row_major::<u8>([1,16]),&Global::from(p),Layout::row_major::<u8>([1,16]));',
    }
    if target=='sm_70':negatives['native_reduction']='let _=SubgroupValue::<_,32>::splat(1u32).reduce_add(SubgroupValue::<_,32>::splat(u32::MAX));'
    for name,body in negatives.items():
        path=out/(name+'.rs');path.write_text('#![no_std]\nuse clumsy_compute::{memory::{CpAsync,TiledCopy,Global},subgroup::{self,SubgroupValue},layout::Layout};\n#[unsafe(no_mangle)] pub unsafe fn bad(p:*const u8){unsafe{'+body+'}}\n')
        log=run(compiler+['--crate-name=negative_'+name,'--crate-type=lib',str(path),'--out-dir',str(out),
            '--emit=llvm-ir='+str(out/(name+'.ll'))],name+'.log',True)
        expected='E0080' if name in {'stage_zero','stage_four','subgroup_width','tile_width'} else 'E0599' if name in {'float_reduce','native_reduction'} else 'E0277'
        if 'error['+expected+']' not in log:raise RuntimeError('negative failed for unrelated reason: '+name)
        if name=='nvidia_wave64' and not all(s in log for s in ['Width<64>','SubgroupWidth']):raise RuntimeError('missing NVIDIA width rejection')
    report['negative_tests']=len(negatives)
    report['sources']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [ROOT/'clumsy-compute/src/subgroup.rs',ROOT/'clumsy-compute/src/subgroup/value.rs',ROOT/'clumsy-compute/src/subgroup/slot.rs',ROOT/'clumsy-compute/src/subgroup/width.rs',ROOT/'clumsy-compute/src/workgroup.rs',
         ROOT/'clumsy-compute/src/subgroup/collective/nvptx.rs',
         ROOT/'clumsy-compute/src/memory/staged.rs',ROOT/'clumsy-compute/src/memory/tile.rs',ROOT/'clumsy-compute/src/big_integer.rs',ROOT/'tools/cooperative-kernels.rs',ROOT/'clumsy-compute/tests/common/subgroup_value.rs',
         ROOT/'clumsy-compute/src/simd.rs',ROOT/'clumsy-compute/src/simd/splat.rs',ROOT/'clumsy-compute/tests/common/byte_splat.rs',ROOT/'tools/cooperative-bigint.rs']}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COOPERATIVE_BUILD_PASS',target,'kernels',len(usage),'no_stack=true',
        'diagnostic_targets',len(report['linked_diagnostic_targets']),'parity',report['parity'],flush=True)

if __name__=='__main__':
    for target in sys.argv[1:] or ['sm_89']:build(target)
