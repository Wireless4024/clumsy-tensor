#!/usr/bin/env python3
"""Build tools/atomics-kernels.rs as an AMD code object and inspect its ISA.
Usage: python3 tools/build-atomics-amdgpu.py --gpu gfx1036
Requires Python 3.11+ (tomllib reads the workspace manifest's patch table).
A generated Cargo fixture under target/ depends on clumsy-compute by path and
rebuilds core, as the AMD arity build does. Run check-atomics-hip separately.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,runpy,subprocess,tomllib
ROOT=Path(__file__).resolve().parents[1]
query_flags=runpy.run_path(str(ROOT/"tools/device_rustflags.py"))["query_flags"]

PLUGIN_LLVM_MAJOR=23
PLUGIN_SOURCE=ROOT/'clumsy-kernels/artifact/src/hsa/amdgpu.cpp'

# Mnemonic spellings per ISA generation (gfx + major), taken from each
# generation's disassembly of this fixture. `native` lists the forms that need
# the plugin's coarse-grained metadata. `system` is the operand marking a
# system-scope instruction on processors where only that scope needs the
# metadata; None means workgroup and device scopes need it as well.
ISA_FORMS={
    'gfx10':{'expected':['global_atomic_add','global_atomic_add_x2','global_atomic_cmpswap','global_atomic_cmpswap_x2',
                         'global_atomic_swap','global_atomic_swap_x2','buffer_gl0_inv','s_waitcnt_vscnt'],
             'native':['global_atomic_umin','global_atomic_smin','global_atomic_umax','global_atomic_smax',
                       'global_atomic_and','global_atomic_or','global_atomic_xor'],
             'system':None},
    'gfx12':{'expected':['global_atomic_add_u32','global_atomic_add_u64','global_atomic_cmpswap_b32','global_atomic_cmpswap_b64',
                         'global_atomic_swap_b32','global_atomic_swap_b64','global_inv','s_wait_storecnt',
                         'scope:SCOPE_SE','scope:SCOPE_DEV','scope:SCOPE_SYS'],
             'native':['global_atomic_min_u32','global_atomic_min_i32','global_atomic_max_u32','global_atomic_max_i32',
                       'global_atomic_and_b32','global_atomic_or_b32','global_atomic_xor_b32'],
             'system':'scope:SCOPE_SYS'},
}
# Compute adds floating-point values through compare-swap loops on AMD
# (clumsy-compute/build/atomic_ir.rs records why), in every address space.
FLOAT_ADD=re.compile(r'\b(global|flat|buffer|ds)_(atomic_)?(pk_)?add_(rtn_)?(f32|f64|bf16|f16)\b')

def llvm_major(text,prefix):
    for line in text.splitlines():
        line=line.strip()
        if line.startswith(prefix):
            digits=re.match(r'\s*(\d+)',line[len(prefix):])
            return int(digits.group(1)) if digits else None
    return None

# Mirror of cargo xtask amdgpu: the plugin is used only when rustc's bundled
# LLVM major and the host llvm-config major both equal the plugin's LLVM major.
def pass_plugin(mode,out,run):
    fallback='atomics that need device-local memory use compare-swap loops'
    if mode=='off':return None,'disabled; '+fallback
    rustc=llvm_major(run(['rustc','-vV'],'rustc.log'),'LLVM version:')
    llvm_config=os.environ.get('LLVM_CONFIG','llvm-config-%d'%PLUGIN_LLVM_MAJOR)
    probe=subprocess.run([llvm_config,'--version'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    host=llvm_major(probe.stdout,'') if probe.returncode==0 else None
    reason=None
    if rustc is None:reason='rustc did not report its LLVM version'
    elif rustc!=PLUGIN_LLVM_MAJOR:reason='rustc uses LLVM %d but the plugin ABI is written for LLVM %d'%(rustc,PLUGIN_LLVM_MAJOR)
    elif host is None:reason='no usable llvm-config (set LLVM_CONFIG)'
    elif host!=rustc:reason='host LLVM %d differs from rustc LLVM %d'%(host,rustc)
    if reason is None:
        cxxflags=[f for f in run([llvm_config,'--cxxflags'],'llvm-cxxflags.log').split() if not f.startswith('-std=')]
        plugin=out/'libclumsy_amdgpu.so'
        try:run([os.environ.get('CXX','clang++'),'-std=c++20','-fPIC','-shared',*cxxflags,str(PLUGIN_SOURCE),'-o',str(plugin)],'plugin-build.log')
        except RuntimeError as error:reason='plugin build failed: '+str(error).splitlines()[-1]
        else:return plugin,'host LLVM %d matches rustc; atomics marked coarse-grained device memory'%host
    if mode=='require':raise RuntimeError('--plugin require: '+reason)
    return None,'skipped, '+reason+'; '+fallback

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',required=True,help='AMD processor, for example gfx1036')
    parser.add_argument('--plugin',choices=['auto','off','require'],default='auto',
        help='LLVM pass plugin marking atomics as coarse-grained device memory (default auto)')
    args=parser.parse_args()
    if not re.fullmatch(r'gfx[0-9a-f]+',args.gpu):raise ValueError('unexpected gfx processor name')
    out=ROOT/'target/memory-atomics'/args.gpu;fixture=out/'fixture';(fixture/'src').mkdir(parents=True,exist_ok=True)
    # The fixture is its own workspace, so it repeats the checkout's path
    # patches; Compute's workspace-inherited dependencies name published versions.
    patch=''.join(json.dumps(name)+'={'+','.join(json.dumps(key)+'='+json.dumps(str((ROOT/value).resolve()) if key=='path' else value)
        for key,value in settings.items())+'}\n'
        for name,settings in tomllib.loads((ROOT/'Cargo.toml').read_text()).get('patch',{}).get('crates-io',{}).items() if 'path' in settings)
    (fixture/'Cargo.toml').write_text('[package]\nname = "atomics_kernels"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n\n'
        '[lib]\ncrate-type = ["cdylib"]\npath = "%s"\n\n[dependencies]\nclumsy-compute = { path = "%s", default-features = false }\n\n'
        '[workspace]\n\n[patch.crates-io]\n%s\n[profile.release]\npanic = "abort"\nopt-level = 3\ncodegen-units = 1\n'%(ROOT/'tools/atomics-kernels.rs',ROOT/'clumsy-compute',patch))
    commands=[]
    def run(command,name,env=None):
        result=subprocess.run(command,cwd=fixture,text=True,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/name).write_text(result.stdout)
        commands.append({'command':command,'exit':result.returncode,'log':name})
        (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if result.returncode!=0:raise RuntimeError(result.stdout)
        return result.stdout
    plugin,plugin_note=pass_plugin(args.plugin,out,run)
    print('AMD plugin:',plugin_note)
    # These images are wave64, so the query asks for it explicitly. The
    # central policy keeps compiler/LTO features and the wave cfg together.
    flags=query_flags(ROOT,'hip','--gpu',args.gpu,'--wave','64','--panic','abort','--link','image')
    # The cfg mirrors cargo xtask amdgpu: Compute's linked atomic leaves carry
    # the plugin's device-local promise only under it. This fixture owns the plugin.
    if plugin:flags+=['-Z','llvm-plugins='+str(plugin),'-C','passes=clumsy-amdgpu','--cfg','clumsy_amdgpu_plugin']
    env=dict(os.environ,CARGO_ENCODED_RUSTFLAGS='\x1f'.join(flags))
    env.pop('CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS',None);env.pop('RUSTFLAGS',None)
    run(['cargo','build','--release','--offline','--target','amdgcn-amd-amdhsa','-Zbuild-std=core','--target-dir',str(out/'cargo')],'cargo.log',env)
    image=out/'cargo/amdgcn-amd-amdhsa/release/atomics_kernels.elf'
    if not image.is_file():raise RuntimeError('missing AMD code object: '+str(image))
    objdump=Path(os.environ.get('LLVM_OBJDUMP','/opt/rocm/llvm/bin/llvm-objdump'))
    disassembly=run([str(objdump),'-d','--mcpu='+args.gpu,str(image)],'atomics.s')
    entries=['rmw_u32','rmw_u64','rmw_i32','rmw_i64','rmw_f32','rmw_f64','subnormal_f32','cas_u32','cas_u64','load_store','unaligned_global']
    found={name:('<%s>:'%name) in disassembly for name in entries}
    missing=[name for name,present in found.items() if not present]
    if missing:raise RuntimeError('AMD image lacks entries: '+str(missing))
    for name in ['handoff','shared_atomics','unaligned_shared']:
        if ('<%s>:'%name) in disassembly:raise RuntimeError('shared-memory entry unexpectedly present on AMD: '+name)
    # The queried policy gives the compiler and LTO the same wave features.
    # Compute's atomic leaves must inline;
    # a remaining call or leaf symbol means the device link refused them, for
    # example over LTO features that differ from their callers'.
    calls=[match.group(1) or match.group(2) for match in re.finditer(r'^[0-9a-f]+ <(clumsy_atomic_\w+)>:|\b(s_swappc_b64)\b',disassembly,re.M)]
    if calls:raise RuntimeError('atomic leaves not inlined: '+str(sorted(set(calls))))
    float_adds=sorted({match.group(0) for match in FLOAT_ADD.finditer(disassembly)})
    if float_adds:raise RuntimeError('native floating-point atomic add present: '+str(float_adds))
    # Without the plugin, Global's address-space annotation stays an identity
    # and the leaves lack LLVM's coarse-grained-memory metadata: atomics are
    # flat accesses, and `native` operations at the scopes that need the
    # metadata expand into compare-swap loops. With it, every operation lowers
    # to its native global instruction at every scope.
    generation='gfx'+args.gpu[3:-2]
    if generation not in ISA_FORMS:raise RuntimeError('no ISA form list for %s; add its spellings from a disassembly'%generation)
    space=lambda form:form if plugin else form.replace('global_atomic','flat_atomic',1)
    native=[space(form) for form in ISA_FORMS[generation]['native']]
    system=ISA_FORMS[generation]['system']
    expected=[space(form) for form in ISA_FORMS[generation]['expected']]+(native if plugin or system else [])
    forms={form:len(re.findall(re.escape(form)+r'\b',disassembly)) for form in dict.fromkeys(expected+native)}
    absent=[form for form in expected if forms[form]==0]
    if absent:raise RuntimeError('expected ISA forms absent: '+str(absent))
    if system:
        lines=[line for line in disassembly.splitlines() if re.search(r'\b(%s)\b'%'|'.join(map(re.escape,native)),line)]
        forms['native at system scope']=sum(system in line for line in lines)
        if plugin and not forms['native at system scope']:raise RuntimeError('no native system-scope forms with the plugin')
        if not plugin and forms['native at system scope']:
            raise RuntimeError('native system-scope forms without the plugin (LLVM rule changed?)')
    elif not plugin:
        present=[form for form in native if forms[form]]
        if present:raise RuntimeError('native forms without the plugin (LLVM rule changed?): '+str(present))
    (out/'results.json').write_text(json.dumps({'gpu':args.gpu,'image':str(image.relative_to(ROOT)),'entries':found,'forms':forms,
        'plugin':{'enabled':plugin is not None,'path':str(plugin) if plugin else None,'note':plugin_note},
        'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'clumsy-compute/src/memory.rs',ROOT/'clumsy-compute/build.rs',ROOT/'tools/atomics-kernels.rs',ROOT/'tools/check-atomics.h',PLUGIN_SOURCE,
             *sorted((ROOT/'clumsy-compute/build').rglob('*.rs')),*sorted((ROOT/'clumsy-compute/src/memory').rglob('*.rs'))]}},indent=2)+'\n')
    print('ATOMICS_AMDGPU_BUILD_PASS',args.gpu,image.relative_to(ROOT),'plugin='+('on' if plugin else 'off'))
    for form,count in forms.items():print(form,count)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError,RuntimeError) as error:raise SystemExit(str(error)) from error
