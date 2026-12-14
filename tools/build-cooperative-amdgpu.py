#!/usr/bin/env python3
"""Build the real compute dependency graph and final AMD cooperative ELF.
Usage: python3 tools/build-cooperative-amdgpu.py --gpu gfx1036 --wave 32 64
Requires Python 3.11+ (tomllib reads the workspace manifest's patch table).
Only explicit native widths are selected. This does not publish an arity artifact.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,runpy,subprocess,tomllib
ROOT=Path(__file__).resolve().parents[1]
query_flags=runpy.run_path(str(ROOT/"tools/device_rustflags.py"))["query_flags"]
TARGET='amdgcn-amd-amdhsa'
# Standalone fixtures do not inherit the repository's source overrides, so the
# path dependency's workspace crates would otherwise resolve against crates.io.
LOCAL_PATCHES='[patch.crates-io]\n'+''.join(json.dumps(name)+'={'+','.join(json.dumps(key)+'='+json.dumps(str((ROOT/value).resolve()) if key=='path' else value)
    for key,value in settings.items())+'}\n'
    for name,settings in tomllib.loads((ROOT/'Cargo.toml').read_text()).get('patch',{}).get('crates-io',{}).items() if 'path' in settings)

def cmpswap(gpu,bits):
    return ('ds_cmpstore_rtn_b' if gpu.startswith('gfx12') else 'ds_cmpst_rtn_b')+str(bits)

# Compute's atomic leaves must be inlined, and LDS floating-point add is a
# compare-swap loop (clumsy-compute/build/atomic_ir.rs), never ds_add_f32/f64.
def lds_atomics(asm,forms,what):
    leaves=sorted(set(re.findall(r'^[0-9a-f]+ <(clumsy_atomic_\w+)>:',asm,re.M)))
    if leaves:raise RuntimeError(what+': atomic leaves not inlined: '+repr(leaves))
    missing=[form for form in forms if not re.search(r'\b'+form+r'\b',asm)]
    if missing:raise RuntimeError(what+': native LDS atomic missing: '+repr(missing))
    if re.search(r'\bds_(pk_)?add_(rtn_)?(f32|f64|f16|bf16)\b',asm):raise RuntimeError(what+': native LDS float add present')

def build(gpu,width,bigdecimal=False):
    out=ROOT/'target/cooperative-amdgpu'/gpu/('wave'+str(width));out.mkdir(parents=True,exist_ok=True)
    fixture=out/'fixture';static_fixture=out/'static-fixture'
    for path,name,source in [(fixture,'clumsy-amdgpu-cooperative','cooperative-amdgpu.rs'),
        (static_fixture,'clumsy-amdgpu-static-shared','static-shared-amdgpu.rs')]:
        path.mkdir(exist_ok=True)
        (path/'Cargo.toml').write_text('\n'.join([
            '[package]','name='+json.dumps(name),'version="0.0.0"','edition="2024"','[workspace]',
            '[lib]','crate-type=["cdylib"]','path='+json.dumps(str(ROOT/'tools'/source)),
            '[dependencies]','clumsy-compute={path='+json.dumps(str(ROOT/'clumsy-compute'))+',default-features=false}',
            '[features]','wave64=[]','bigdecimal=[]','[profile.release]','panic="abort"',LOCAL_PATCHES,
        ]))
    # Raw multi-argument fixture: no plugin; compiler and LTO share this wave.
    flags=query_flags(ROOT,'hip','--gpu',gpu,'--wave',str(width),'--panic','abort','--link','image')
    env=dict(os.environ);env.pop('RUSTFLAGS',None);env.pop('CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS',None)
    env['CARGO_ENCODED_RUSTFLAGS']='\x1f'.join(flags)
    records=[]
    def run(cmd,label):
        p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
        (out/(label+'.stdout')).write_text(p.stdout);(out/(label+'.stderr')).write_text(p.stderr)
        records.append(dict(command=cmd,exit=p.returncode,stdout=label+'.stdout',stderr=label+'.stderr'))
        (out/'commands.json').write_text(json.dumps(dict(flags=flags,commands=records),indent=2)+'\n')
        if p.returncode:
            errors=[]
            for line in p.stdout.splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('reason')=='compiler-message' and r['message']['level']=='error':errors.append(r['message'].get('rendered') or r['message']['message'])
            raise RuntimeError(label+' failed\n'+p.stderr[-12000:]+'\n'.join(errors)[-12000:])
        return p.stdout
    cmd=['cargo','rustc','--manifest-path',str(fixture/'Cargo.toml'),'--lib','--release','--offline',
        '--no-default-features','--target',TARGET,'-Zbuild-std=core','--crate-type=cdylib','--message-format=json',
        '--target-dir',str(out/'cargo')]
    if (fixture/'Cargo.lock').exists():cmd.append('--locked')
    features=(['wave64'] if width==64 else [])+(['bigdecimal'] if bigdecimal else [])
    if features:cmd+=['--features',','.join(features)]
    result=run(cmd+['--','--emit=llvm-ir='+str(out/'cooperative.ll')+',link'],'cargo')
    artifacts=[p for line in result.splitlines() for r in [json.loads(line)]
        if r.get('reason')=='compiler-artifact' and r['target']['name']=='clumsy_amdgpu_cooperative'
        for p in r['filenames'] if p.endswith('.elf')]
    if len(artifacts)!=1:raise RuntimeError('expected one final ELF: '+repr(artifacts))
    path=Path(artifacts[0]);image=path.read_bytes();hsaco=out/'cooperative.hsaco';hsaco.write_bytes(image)
    if image[:4]!=b'\x7fELF' or image[4:6]!=b'\x02\x01' or image[7]!=64:raise RuntimeError('not HSA ELF64')
    metadata=run(['llvm-readobj-23','--file-headers','--dyn-symbols','--notes',str(hsaco)],'code-object')
    if 'EM_AMDGPU' not in metadata or 'amdgcn-amd-amdhsa-unknown-'+gpu not in metadata:raise RuntimeError('wrong AMD target')
    widths=re.findall(r'\.wavefront_size:\s+(\d+)',metadata)
    entries=re.findall(r'^\s+\.symbol:\s+(\w+)\.kd\s*$',metadata,re.M)
    expected={'unsigned','bigint_add','bigint_sub','bigint_compare','filtered','handoff_global','handoff_lds','phases_global','phases_lds','geometry',
        'copy_prefix','shared_io','shared_atomics','stage1w1b4','stage2w3b8','stage3w4b16'}|{p+t for p in ['exchange_','groups_'] for t in ['i8','u64','f32','f64']}
    expected.update({'default_width','splat_bytes'})
    expected.update({'bigint_native_width','bigint_mul_word','bigint_mul_word_chain','bigint_mul_word_scalar_chain'})
    if bigdecimal:expected.update('decimal_'+mode+'_'+str(n) for mode in ('scalar','grouped','cooperative') for n in (3,15,33))
    if set(entries)!=expected or len(widths)!=len(entries) or set(widths)!={str(width)}:raise RuntimeError('wrong kernel set/native width: '+repr((entries,widths)))
    asm=run(['llvm-objdump-23','--mcpu='+gpu,'-d',str(hsaco)],'disassembly')
    if 'v_readlane_b32' not in asm or 's_barrier' not in asm:raise RuntimeError('native broadcast/barrier missing')
    ir=(out/'cooperative.ll').read_text()
    if len(re.findall(r'^@.* = external .*addrspace\(3\) global \[0 x i8\]',ir,re.M))!=1:
        raise RuntimeError('launch-sized LDS must have one LLVM identity across handle users')
    for instruction in [r'load .*ptr addrspace\(3\)',r'store .*ptr addrspace\(3\)',r'@llvm.memcpy.p3.',r'@llvm.memset.p3.']:
        if not re.search(instruction,ir):raise RuntimeError('missing native LDS lowering: '+instruction)
    # Atomics are calls to Compute's leaves in rustc's IR and become LDS
    # instructions only at the device link, so they are checked in the ISA.
    lds_atomics(asm,['ds_add_u64','ds_min_i32',cmpswap(gpu,32),cmpswap(gpu,64)],'cooperative')
    # The production builder validates one aggregate argument; the cooperative
    # fixture above deliberately uses the raw multi-argument HIP ABI without a plugin.
    env.pop('CARGO_ENCODED_RUSTFLAGS',None)
    cmd=['cargo','run','--locked','--offline','-p','clumsy-kernels-artifact','--features','cli','--','build-hsa',
        '--manifest-path',str(static_fixture/'Cargo.toml'),'--gpu',gpu,'--wave',str(width),'--name','static_shared',
        '--out-dir',str(out),'--target-dir',str(out/'static'),'--offline','--plugin','require']
    if (static_fixture/'Cargo.lock').exists():cmd.append('--locked')
    if width==64:cmd+=['--features','wave64']
    run(cmd,'static-build')
    static_image=(out/('static_shared.'+gpu+'.hsaco')).read_bytes();static_hsaco=out/'static-shared.hsaco';static_hsaco.write_bytes(static_image)
    metadata=run(['llvm-readobj-23','--file-headers','--dyn-symbols','--notes',str(static_hsaco)],'static-code-object')
    if set(re.findall(r'^\s+\.symbol:\s+(\w+)\.kd\s*$',metadata,re.M))!={'static_shared','static_dynamic_shared'}:
        raise RuntimeError('wrong static shared kernel set')
    if re.findall(r'\.wavefront_size:\s+(\d+)',metadata)!=[str(width)]*2:raise RuntimeError('wrong static shared native width')
    ir=(out/'static/static_shared.ll').read_text()
    if re.search(r'^declare .*@__clumsy_amdgpu_shared_memory_requires_plugin\b',ir,re.M):raise RuntimeError('static LDS marker was not lowered')
    if not re.search(r'^@.* = internal addrspace\(3\) global ',ir,re.M):raise RuntimeError('static LDS allocation missing')
    for instruction in [r'load .*ptr addrspace\(3\)',r'store .*ptr addrspace\(3\)']:
        if not re.search(instruction,ir):raise RuntimeError('missing static LDS lowering: '+instruction)
    lds_atomics(run(['llvm-objdump-23','--mcpu='+gpu,'-d',str(static_hsaco)],'static-disassembly'),['ds_add_u32'],'static')
    sources=['clumsy-compute/src/subgroup.rs','clumsy-compute/src/subgroup/width.rs','clumsy-compute/src/subgroup/value.rs','clumsy-compute/src/subgroup/slot.rs',
        'clumsy-compute/src/subgroup/amdgpu.rs','clumsy-compute/src/subgroup/collective/amdgpu.rs','clumsy-compute/src/workgroup.rs','clumsy-compute/src/big_integer.rs','clumsy-gpu-intrinsics/codegen.rs',
        'clumsy-compute/tests/common/subgroup_width.rs','clumsy-compute/tests/common/staged_copy.rs','clumsy-compute/tests/common/byte_splat.rs',
        'clumsy-compute/src/simd.rs','clumsy-compute/src/simd/splat.rs',
        'clumsy-compute/src/memory.rs','clumsy-compute/src/memory/shared.rs','clumsy-compute/src/memory/amdgpu.rs','clumsy-compute/src/memory/launch.rs',
        'clumsy-kernels/artifact/src/hsa.rs','clumsy-kernels/artifact/src/hsa/amdgpu.cpp',
        'tools/cooperative-amdgpu.rs','tools/cooperative-shared-amdgpu.rs','tools/static-shared-amdgpu.rs','tools/cooperative-bigint.rs',
        'tools/cooperative-decimal.rs','clumsy-compute/src/dtype/big_decimal.rs','clumsy-compute/src/dtype/big_decimal/arithmetic.rs',
        'clumsy-compute/src/dtype/big_decimal/cooperative.rs']
    receipt=dict(gpu=gpu,wave=width,bigdecimal=bigdecimal,entries=entries,artifact=str(hsaco),sha256=hashlib.sha256(image).hexdigest(),
        static_artifact=str(static_hsaco),static_sha256=hashlib.sha256(static_image).hexdigest(),
        rustc=run(['rustc','-vV'],'rustc'),sources={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources})
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('COOPERATIVE_AMDGPU_BUILD_PASS',gpu,'wave',width,'entries',len(entries),'static_entries',2,hsaco,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',required=True);p.add_argument('--wave',type=int,choices=[32,64],nargs='+',default=[32]);p.add_argument('--bigdecimal',action='store_true',help='include the nine decimal controls');a=p.parse_args()
    if not re.fullmatch(r'gfx[0-9a-f]+',a.gpu):p.error('expected explicit gfx processor')
    for width in a.wave:build(a.gpu,width,a.bigdecimal)
