#!/usr/bin/env bash
# Source from the repository root before ordinary Cargo commands.
# https://docs.nvidia.com/deploy/nvidia-smi/index.html
# https://doc.rust-lang.org/cargo/reference/config.html#targettriplerustflags

if [ -z "${BASH_VERSION:-}" ]; then
    printf '%s\n' 'cuda-env: source this file from Bash.' >&2
    return 2 2>/dev/null || exit 2
fi
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    printf '%s\n' 'cuda-env: use source tools/cuda-env.sh [--gpu INDEX|UUID|PCI_ID].' >&2
    exit 2
fi
if declare -F __clumsy_cuda_env >/dev/null; then
    printf '%s\n' 'cuda-env: helper function name already exists; environment unchanged.' >&2
    return 2
fi

__clumsy_cuda_env() {
    # Leave no helper function or temporary variables in the caller's shell.
    unset -f __clumsy_cuda_env
    local gpu='' query row uuid='' cap='' major minor sm cpus cpu rest
    local scheduler=1 noalias=1 wrapper legacy_wrapper dir root xtask prepared suffix='' linker=${CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER:-}
    local plugin='' managed_plugin declaration attributes destination token next combined found=0 count=0 i
    local -a selection=() words=() flags=() kept=() prepare_args=()
    local IFS=$' \t\n'
    while (( $# )); do
        case $1 in
            --gpu)
                if [[ -n $gpu || $# -lt 2 || -z ${2-} ]]; then
                    printf '%s\n' 'cuda-env: supply --gpu once, with one index, UUID, or PCI bus ID.' >&2
                    return 2
                fi
                gpu=$2; shift 2
                ;;
            --no-scheduler-overrides) scheduler=0; shift ;;
            --noalias=false) noalias=0; shift ;;
            --noalias=true) noalias=1; shift ;;
            -h|--help)
                printf '%s\n' 'source tools/cuda-env.sh [--gpu INDEX|UUID|PCI_ID] [--no-scheduler-overrides] [--noalias=false]' \
                    'With no selector, exactly one physical GPU must be reported by nvidia-smi.' \
                    'Sets the NVPTX SM and, with the standard linker, tuned scheduling and NoAlias lowering.' \
                    'Prepares native tools through prebuilt xtask (CLUMSY_XTASK may select it).' \
                    'NoAlias lowering requires matching LLVM 23 development tools; --noalias=false skips it.' \
                    'Does not change PTX/debug settings, CUDA_VISIBLE_DEVICES, or the working directory.'
                return 0
                ;;
            *) printf 'cuda-env: unknown argument: %s\n' "$1" >&2; return 2 ;;
        esac
    done

    # Even an empty global override masks Cargo's target-specific flags.
    if [[ ${RUSTFLAGS+x} || ${CARGO_ENCODED_RUSTFLAGS+x} ]]; then
        printf '%s\n' 'cuda-env: RUSTFLAGS or CARGO_ENCODED_RUSTFLAGS is set and masks target flags; resolve it explicitly first.' >&2
        return 1
    fi
    if [[ ${CUDA_VISIBLE_DEVICES+x} && -z $gpu ]]; then
        printf '%s\n' 'cuda-env: CUDA_VISIBLE_DEVICES is set; select the physical nvidia-smi GPU explicitly with --gpu.' >&2
        return 1
    fi
    # Do not assign through a nameref/array, an attribute that transforms text,
    # or a readonly variable. Export only after all preparation succeeds.
    for destination in CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS CLUMSY_NVPTX_OPT_PLUGIN CLUMSY_NATIVE_PLUGIN; do
        declaration=$(declare -p "$destination" 2>/dev/null) || declaration=''
        if [[ -n $declaration ]]; then
            attributes=${declaration#declare }; attributes=${attributes%% *}
            if [[ -n ${attributes//[x-]/} ]]; then
                printf 'cuda-env: %s must be a writable scalar string; environment unchanged.\n' "$destination" >&2
                return 1
            fi
        fi
    done

    [[ -z $gpu ]] || selection+=("--id=$gpu")
    if ! query=$(command nvidia-smi "${selection[@]}" --query-gpu=uuid,compute_cap --format=csv,noheader,nounits); then
        printf '%s\n' 'cuda-env: nvidia-smi query failed; environment unchanged.' >&2
        return 1
    fi
    while IFS= read -r row; do
        row=${row#"${row%%[![:space:]]*}"}; row=${row%"${row##*[![:space:]]}"}
        [[ -n $row ]] || continue
        count=$((count + 1))
        uuid=${row%%,*}; cap=${row#*,}
    done <<< "$query"
    if (( count != 1 )); then
        printf 'cuda-env: expected one GPU, got %s; select one with --gpu (index, UUID, or PCI bus ID).\n' "$count" >&2
        return 1
    fi
    uuid=${uuid#"${uuid%%[![:space:]]*}"}; uuid=${uuid%"${uuid##*[![:space:]]}"}
    cap=${cap#"${cap%%[![:space:]]*}"}; cap=${cap%"${cap##*[![:space:]]}"}
    major=${cap%.*}; minor=${cap##*.}
    if [[ $uuid != GPU-?* || $cap != *.* || -z $major || $major == *[!0-9]* || $major == 0* || $minor != [0-9] ]]; then
        printf 'cuda-env: invalid GPU identity/compute capability: %s, %s; environment unchanged.\n' "$uuid" "$cap" >&2
        return 1
    fi
    sm="sm_${major}${minor}"
    if ! cpus=$("${RUSTC:-rustc}" --target nvptx64-nvidia-cuda --print target-cpus); then
        printf '%s\n' 'cuda-env: cannot query rustc NVPTX targets; environment unchanged.' >&2
        return 1
    fi
    while read -r cpu rest; do
        if [[ $cpu == "$sm" ]]; then found=1; break; fi
    done <<< "$cpus"
    if (( !found )); then
        printf 'cuda-env: selected rustc does not advertise %s; no substitute target was exported.\n' "$sm" >&2
        return 1
    fi

    dir=${BASH_SOURCE[0]%/*}
    [[ $dir != "${BASH_SOURCE[0]}" ]] || dir=.
    root=$(CDPATH= cd -P -- "$dir/.." && printf '%s' "$PWD") || return 1
    case $OSTYPE in
        msys*|cygwin*|win32*)
            suffix=.exe
            root=$(command cygpath -am "$root") || { printf '%s\n' 'cuda-env: Windows Bash requires cygpath; use the documented PowerShell setup instead.' >&2; return 1; }
            ;;
    esac
    wrapper=$root/target/nvptx-linker/nvptx-linker$suffix
    managed_plugin=$root/target/nvptx-linker/libclumsy_native.so
    [[ -z $suffix ]] || managed_plugin=$root/target/nvptx-linker/clumsy_native.dll
    legacy_wrapper=$root/tools/nvptx-linker
    # Cargo splits this variable on whitespace. Remove our own previous selection,
    # but leave an explicitly supplied linker and all unrelated options untouched.
    while read -r -a words; do flags+=("${words[@]}"); done \
        <<< "${CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS-}"
    for ((i = 0; i < ${#flags[@]}; i++)); do
        token=${flags[i]}
        case $token in
            -C|--codegen)
                if (( i + 1 == ${#flags[@]} )); then
                    printf '%s\n' 'cuda-env: existing target flags end with an incomplete codegen option; environment unchanged.' >&2
                    return 1
                fi
                i=$((i + 1)); next=${flags[i]}
                case $next in
                    target-cpu=*|"linker=$wrapper"|"linker=$legacy_wrapper") ;;
                    linker=*) linker=$next; kept+=("$token" "$next") ;;
                    *) kept+=("$token" "$next") ;;
                esac
                ;;
            -Ctarget-cpu=*|--codegen=target-cpu=*) ;;
            --cfg=clumsy_noalias_plugin) ;;
            "-Clinker=$wrapper"|"--codegen=linker=$wrapper"|"-Clinker=$legacy_wrapper"|"--codegen=linker=$legacy_wrapper") ;;
            -Clinker=*|--codegen=linker=*) linker=$token; kept+=("$token") ;;
            --) printf '%s\n' 'cuda-env: existing target flags contain --, which would hide the SM override.' >&2; return 1 ;;
            *) kept+=("$token") ;;
        esac
    done
    kept+=(-C "target-cpu=$sm")
    if (( scheduler )) && [[ -z $linker ]]; then
        if [[ $wrapper == *[[:space:]]* ]]; then
            printf '%s\n' 'cuda-env: target rustflags cannot represent a linker path containing whitespace; use xtask cuda or the documented Cargo array configuration.' >&2
            return 1
        fi
        xtask=${CLUMSY_XTASK:-$root/target/release/xtask$suffix}
        case $xtask in /*|[a-zA-Z]:/*|[a-zA-Z]:\\*) ;; *) xtask=$root/$xtask ;; esac
        if [[ ! -x $xtask ]]; then
            printf '%s\n' 'cuda-env: prebuilt xtask is missing; run cargo build --release --locked -p xtask --target-dir target, or set CLUMSY_XTASK.' >&2
            return 1
        fi
        (( !noalias )) || prepare_args+=(--noalias)
        if ! prepared=$("$xtask" nvptx-linker --root "$root" "${prepare_args[@]}"); then
            printf '%s\n' 'cuda-env: native tool preparation failed; environment unchanged.' >&2
            return 1
        fi
        # Native Windows paths must have the same spelling on repeated sourcing.
        [[ -z $suffix ]] || prepared=${prepared//\\//}
        if (( noalias )); then
            plugin=${prepared#*$'\n'}
            prepared=${prepared%%$'\n'*}
            if [[ $plugin != "$managed_plugin" ]]; then
                printf '%s\n' 'cuda-env: xtask returned an unexpected native plugin path; environment unchanged.' >&2
                return 1
            fi
            kept+=(--cfg=clumsy_noalias_plugin)
        fi
        if [[ $prepared != "$wrapper" ]]; then
            printf '%s\n' 'cuda-env: xtask returned an unexpected native linker path; environment unchanged.' >&2
            return 1
        fi
        kept+=("-Clinker=$wrapper")
    fi
    IFS=' '; combined=${kept[*]}
    printf 'cuda-env: %s -> %s\n' "$uuid" "$sm" >&2
    export CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS="$combined"
    if [[ -n $plugin ]]; then
        export CLUMSY_NVPTX_OPT_PLUGIN="$plugin" CLUMSY_NATIVE_PLUGIN="$plugin"
    else
        [[ ${CLUMSY_NVPTX_OPT_PLUGIN-} != "$managed_plugin" ]] || unset CLUMSY_NVPTX_OPT_PLUGIN
        [[ ${CLUMSY_NATIVE_PLUGIN-} != "$managed_plugin" ]] || unset CLUMSY_NATIVE_PLUGIN
    fi
}

__clumsy_cuda_env "$@"
