// LLVM pass plugin for the AMD device build, loaded by `cargo xtask amdgpu`
// through `-Zllvm-plugins` / `-Cpasses` when the host LLVM major version
// matches rustc's bundled LLVM, for what Rust cannot express:
//
// - Every atomic gets the coarse-grained-memory opt-out metadata, exactly as
//   hipcc attaches it to HIP sources. Without `!amdgpu.no.fine.grained.memory`
//   LLVM must assume an atomic may target fine-grained (host-coherent or peer)
//   memory and expands min, max, and, or and xor into compare-swap loops on
//   gfx10+. The promise therefore holds for the whole device image: Memory
//   atomics address device-local allocations only.
//   https://llvm.org/docs/AMDGPUUsage.html#memory-model
// - Entry-local LAUNCH_BOUNDS asm comments describe flat workgroup size and an
//   optional VGPR budget per lane. flat-work-group-size=N is the package fallback.
//   https://llvm.org/docs/AMDGPUUsage.html#amdgpu-function-attributes
// - Static shared_memory! markers become per-declaration, per-shape AS3 globals.
//   LLVM owns LDS layout and static resource accounting; no dynamic bytes are used.
// - shared_barrier's fence markers become workgroup release/acquire fences,
//   restricted to LDS by the same MMRA tag as MLIR's LDSBarrierOpLowering.
//   The convergent execution barrier is already present in the input IR.
// - Global's clumsy.global pointer annotations preserve address space 1 through
//   the generic Rust pointer ABI. Unannotated raw pointers retain flat addressing.
#ifndef CLUMSY_NATIVE_NOALIAS_H
#include "../native/noalias.h"
#endif
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <string>
using namespace llvm;

namespace {
bool lowerGlobal(Module &M) {
  Function *Annotation = M.getFunction("llvm.ptr.annotation.p0.p0");
  if (!Annotation) return false;
  SmallVector<CallInst *, 8> Calls;
  for (User *U : Annotation->users()) {
    auto *Call = dyn_cast<CallInst>(U);
    StringRef Name;
    if (Call && Call->getCalledFunction() == Annotation &&
        getConstantStringInfo(Call->getArgOperand(1), Name) && Name == "clumsy.global")
      Calls.push_back(Call);
  }
  for (CallInst *Call : Calls) {
    IRBuilder<> Builder(Call);
    // Global and flat pointers have the same bits for global memory. An
    // addrspacecast round trip would fold away the promise before inference.
    Value *Bits = Builder.CreatePtrToInt(Call->getArgOperand(0), Builder.getIntPtrTy(M.getDataLayout(), 1));
    Value *Global = Builder.CreateIntToPtr(Bits, PointerType::get(M.getContext(), 1));
    Call->replaceAllUsesWith(Builder.CreateAddrSpaceCast(Global, Call->getType()));
    Call->eraseFromParent();
  }
  return !Calls.empty();
}
struct GlobalPointers : PassInfoMixin<GlobalPointers> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    return M.getTargetTriple().getArch() == Triple::amdgpu && lowerGlobal(M)
        ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};
bool lowerShared(Module &M) {
  Function *Marker = M.getFunction("__clumsy_amdgpu_shared_memory_requires_plugin");
  if (!Marker) return false;
  SmallVector<CallInst *, 8> Calls;
  for (User *U : Marker->users()) {
    auto *Call = dyn_cast<CallInst>(U);
    if (!Call || Call->getCalledFunction() != Marker || Call->arg_size() != 3)
      report_fatal_error("shared_memory!: invalid AMD declaration marker");
    Calls.push_back(Call);
  }
  for (CallInst *Call : Calls) {
    auto *Site = dyn_cast<GlobalVariable>(Call->getArgOperand(0)->stripPointerCasts());
    auto *Bytes = dyn_cast<ConstantInt>(Call->getArgOperand(1));
    auto *Alignment = dyn_cast<ConstantInt>(Call->getArgOperand(2));
    if (!Site || !Bytes || !Alignment || Bytes->isZero() || Bytes->getZExtValue() > UINT32_MAX ||
        !isPowerOf2_64(Alignment->getZExtValue()) || Alignment->getZExtValue() > Value::MaximumAlignment)
      report_fatal_error("shared_memory!: AMD requires a static site, constant extent and valid alignment");
    // Rust statics in generic functions retain one identity. Different shapes at
    // that site need distinct allocations; repeated uses of one shape must alias.
    std::string Name = (Site->getName() + ".clumsy_lds." + Twine(Bytes->getZExtValue()) +
                       "." + Twine(Alignment->getZExtValue())).str();
    GlobalVariable *Storage = M.getNamedGlobal(Name);
    if (!Storage) {
      auto *Ty = ArrayType::get(Type::getInt8Ty(M.getContext()), Bytes->getZExtValue());
      Storage = new GlobalVariable(M, Ty, false, GlobalValue::InternalLinkage,
                                   UndefValue::get(Ty), Name, nullptr, GlobalValue::NotThreadLocal, 3);
      Storage->setAlignment(Align(Alignment->getZExtValue()));
    }
    Call->replaceAllUsesWith(ConstantExpr::getAddrSpaceCast(Storage, Call->getType()));
    Call->eraseFromParent();
    Site->removeDeadConstantUsers();
    if (Site->use_empty()) Site->eraseFromParent();
  }
  Marker->eraseFromParent();
  return true;
}
bool lowerLdsFence(Module &M, StringRef Name, AtomicOrdering Order) {
  Function *Marker = M.getFunction(Name);
  if (!Marker) return false;
  SmallVector<CallInst *, 8> Calls;
  for (User *U : Marker->users()) {
    auto *Call = dyn_cast<CallInst>(U);
    if (!Call || Call->getCalledFunction() != Marker || Call->arg_size() != 0 ||
        !Call->getType()->isVoidTy())
      report_fatal_error("shared_barrier: invalid AMD fence marker");
    Calls.push_back(Call);
  }
  LLVMContext &Context = M.getContext();
  auto Scope = Context.getOrInsertSyncScopeID("workgroup");
  auto *Local = MDNode::get(Context, {MDString::get(Context, "amdgpu-synchronize-as"),
                                    MDString::get(Context, "local")});
  for (CallInst *Call : Calls) {
    IRBuilder<> Builder(Call);
    // workgroup-one-as would suppress the LDS completion waits needed by a
    // barrier. Keep cross-address-space synchronization and relax only its MMRA.
    auto *Fence = Builder.CreateFence(Order, Scope);
    Fence->setMetadata("mmra", Local);
    Call->eraseFromParent();
  }
  Marker->eraseFromParent();
  return true;
}
// LLVM takes a minimum wave count per SIMD, not a register count or an
// occupancy promise. Use the entry's subtarget, including feature overrides.
std::optional<unsigned> wavesForRegisters(Function &F, unsigned Threads, unsigned Registers) {
  if (!F.hasFnAttribute("target-cpu")) return std::nullopt;
  StringRef CPU = F.getFnAttribute("target-cpu").getValueAsString();
  auto Kind = AMDGPU::parseArchAMDGCN(CPU);
  if (Kind == AMDGPU::GK_NONE) return std::nullopt;
  const Triple &TT = F.getParent()->getTargetTriple();
  std::string Error;
  auto *Target = TargetRegistry::lookupTarget(TT, Error);
  if (!Target) return std::nullopt;
  StringRef Features = F.hasFnAttribute("target-features") ? F.getFnAttribute("target-features").getValueAsString() : "";
  auto STI = std::unique_ptr<MCSubtargetInfo>(Target->createMCSubtargetInfo(TT, CPU, Features));
  if (!STI) return std::nullopt;
  unsigned Width = STI->checkFeatures("+wavefrontsize32") ? 32 : STI->checkFeatures("+wavefrontsize64") ? 64 : 0;
  if (!Width) return std::nullopt;
  // LLVM 23 AMDGPU IsaInfo's static VGPR allocation units. The plugin loads
  // into rustc, which does not export LLVM's private AMDGPU utility library.
  // Count 32-bit words per SIMD and per allocation unit, independent of width.
  bool RDNA = AMDGPU::getArchAttrAMDGCN(Kind) & AMDGPU::FEATURE_WGP;
  bool Unified = STI->checkFeatures("+gfx90a-insts");
  bool Large = STI->checkFeatures("+1536-physical-vgprs");
  bool Gfx103Plus = STI->checkFeatures("+gfx10-3-insts");
  unsigned Capacity = Large ? 49152 : (RDNA || Unified) ? 32768 : 16384;
  unsigned Unit = Large ? 768 : (Gfx103Plus || Unified) ? 512 : 256;
  unsigned Limit = RDNA ? (Gfx103Plus ? 16 : 20) : Unified ? 8 : 10;

  // Fit whole allocation units *within the target*. This is not the inverse
  // question of how many waves fit after rounding an actual allocation up.
  unsigned Units = std::max(1u, Registers / (Unit / Width));
  unsigned Waves = std::min(Limit, Capacity / Unit / Units);
  // RDNA CU mode shares a workgroup across two SIMDs rather than four.
  // Never ask LLVM for fewer waves than one maximum-size group requires.
  unsigned SIMDs = RDNA && STI->checkFeatures("+cumode") ? 2 : 4;
  unsigned GroupMinimum = divideCeil(Threads, Width * SIMDs);
  return std::max(GroupMinimum, Waves);
}

bool lowerLaunchBounds(Function &F, unsigned DefaultMax) {
  CallInst *Marker = nullptr;
  unsigned Max = DefaultMax, Waves = 0;
  for (BasicBlock &B : F) {
    for (Instruction &I : B) {
      auto *Call = dyn_cast<CallInst>(&I);
      auto *Asm = Call ? dyn_cast<InlineAsm>(Call->getCalledOperand()) : nullptr;
      if (!Asm) continue;
      StringRef Text = Asm->getAsmString().trim();
      if (!Text.consume_front("//")) continue;
      Text = Text.ltrim();
      if (!Text.consume_front("LAUNCH_BOUNDS:")) continue;
      auto fail = [&](StringRef Why) {
        F.getContext().emitError(&I, "LAUNCH_BOUNDS in " + F.getName() + ": " + Why);
        return false;
      };
      if (F.getCallingConv() != CallingConv::AMDGPU_KERNEL || Marker || !Call->getType()->isVoidTy() ||
          Call->arg_size() != 0 || !Asm->getConstraintString().empty())
        return fail("expected one standalone asm comment in a kernel entry");
      SmallVector<StringRef, 2> Fields;
      SplitString(Text, Fields);
      unsigned Registers = 0;
      if (Fields.empty() || Fields.size() > 2 || !Fields[0].consume_front("max_threads=") ||
          Fields[0].getAsInteger(10, Max) || Max == 0 || Max > 1024 ||
          (Fields.size() == 2 && (!Fields[1].consume_front("target_registers_per_thread=") ||
                                 Fields[1].getAsInteger(10, Registers) || Registers == 0)))
        return fail("expected max_threads=1..1024 and optional target_registers_per_thread=N (positive integer)");
      if (Registers) {
        auto Hint = wavesForRegisters(F, Max, Registers);
        if (!Hint) return fail("cannot derive a VGPR budget for this kernel's target and wave mode");
        Waves = *Hint;
      }
      if (F.hasFnAttribute("amdgpu-flat-work-group-size") || F.hasFnAttribute("amdgpu-waves-per-eu"))
        return fail("entry already has launch bounds");
      Marker = Call;
    }
  }
  if (!Max || F.getCallingConv() != CallingConv::AMDGPU_KERNEL) return false;
  F.addFnAttr("amdgpu-flat-work-group-size", "1," + std::to_string(Max));
  if (Waves) F.addFnAttr("amdgpu-waves-per-eu", std::to_string(Waves));
  if (Marker) Marker->eraseFromParent();
  return true;
}
struct ClumsyAmdgpu : PassInfoMixin<ClumsyAmdgpu> {
  unsigned MaxFlatWorkGroupSize;
  explicit ClumsyAmdgpu(unsigned Max) : MaxFlatWorkGroupSize(Max) {}
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    if (M.getTargetTriple().getArch() != Triple::amdgpu) return PreservedAnalyses::all();
    MDNode *Empty = MDNode::get(M.getContext(), {});
    bool Changed = lowerShared(M);
    Changed |= lowerLdsFence(M, "__clumsy_amdgpu_lds_release_requires_plugin", AtomicOrdering::Release);
    Changed |= lowerLdsFence(M, "__clumsy_amdgpu_lds_acquire_requires_plugin", AtomicOrdering::Acquire);
    for (Function &F : M) {
      Changed |= lowerLaunchBounds(F, MaxFlatWorkGroupSize);
      for (BasicBlock &B : F)
        for (Instruction &I : B)
          if (isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I)) {
            I.setMetadata("amdgpu.no.fine.grained.memory", Empty);
            I.setMetadata("amdgpu.no.remote.memory", Empty);
          }
    }
    // Atomic metadata alone changes nothing an analysis observes.
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};
// `clumsy-amdgpu`, or `clumsy-amdgpu<flat-work-group-size=N>` with N from 1 to 1024.
bool parsePass(StringRef Name, unsigned &Max) {
  if (!Name.consume_front("clumsy-amdgpu")) return false;
  Max = 0;
  if (Name.empty()) return true;
  if (!Name.consume_front("<flat-work-group-size=") || !Name.consume_back(">")) return false;
  return !Name.getAsInteger(10, Max) && Max >= 1 && Max <= 1024;
}
}  // namespace

#ifdef _WIN32
extern "C" __declspec(dllexport) PassPluginLibraryInfo llvmGetPassPluginInfo() {
#else
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
#endif
  return {LLVM_PLUGIN_API_VERSION, "clumsy-amdgpu", LLVM_VERSION_STRING, [](PassBuilder &PB) {
    clumsy::registerReadOnlyInputs(PB);
    // Consume the annotation before inlining can replace its returned pointer
    // with the original generic pointer, notably in Memory::copy_to.
    PB.registerPipelineStartEPCallback([](ModulePassManager &MPM, OptimizationLevel) {
      MPM.addPass(GlobalPointers());
    });
    PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
      unsigned Max;
      if (!parsePass(Name, Max)) return false;
      MPM.addPass(ClumsyAmdgpu(Max));
      return true;
    });
  }};
}
