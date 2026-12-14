// Invocation-scoped read sets for Global<T, NoAlias>. The Rust marker carries
// an actual transfer width and alignment, not a borrowed allocation extent.
#ifndef CLUMSY_NATIVE_NOALIAS_H
#define CLUMSY_NATIVE_NOALIAS_H
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Triple.h"

#if LLVM_VERSION_MAJOR != 23
#error "Clumsy native lowering requires LLVM 23"
#endif

namespace clumsy {
using namespace llvm;

inline void addScope(Instruction &I, unsigned Kind, MDNode *List) {
  I.setMetadata(Kind, MDNode::concatenate(I.getMetadata(Kind), List));
}

class ReadOnlyInputs : public PassInfoMixin<ReadOnlyInputs> {
  static void reject(const Twine &Reason) {
    report_fatal_error(Twine("Clumsy NoAlias load: ") + Reason);
  }

  static bool genericPointer(Type *T) {
    return T->isPointerTy() && T->getPointerAddressSpace() == 0;
  }

  static Type *representation(LLVMContext &C, unsigned Bytes) {
    if (Bytes <= 8 && isPowerOf2_32(Bytes))
      return IntegerType::get(C, Bytes * 8);
    // Both forms have exactly Bytes store-size bytes, including non-power-of-two
    // representations. Explicit alignment belongs to the original access.
    return Bytes % 4 == 0
        ? FixedVectorType::get(Type::getInt32Ty(C), Bytes / 4)
        : FixedVectorType::get(Type::getInt8Ty(C), Bytes);
  }

public:
  static bool isRequired() { return true; }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    auto *Symbol = M.getNamedValue("__clumsy_noalias_load_requires_plugin");
    if (!Symbol) return PreservedAnalyses::all();
    auto *Marker = dyn_cast<Function>(Symbol);
    if (!Marker || !Marker->isDeclaration()) reject("expected an external marker declaration");
    auto *FT = Marker->getFunctionType();
    if (!FT->getReturnType()->isVoidTy() || FT->isVarArg() || FT->getNumParams() != 4 ||
        !genericPointer(FT->getParamType(0)) || !genericPointer(FT->getParamType(1)) ||
        !FT->getParamType(2)->isIntegerTy(64) || !FT->getParamType(3)->isIntegerTy(64) ||
        Marker->getCallingConv() != CallingConv::C)
      reject("expected void(ptr output, ptr source, i64 bytes, i64 alignment)");

    SmallVector<CallInst *, 16> Calls;
    for (User *U : Marker->users()) {
      auto *Call = dyn_cast<CallInst>(U);
      if (!Call || Call->getCalledOperand() != Marker || Call->getFunctionType() != FT ||
          Call->getCallingConv() != CallingConv::C || Call->hasOperandBundles() || Call->isMustTailCall())
        reject("expected a direct C call without operand bundles or musttail");
      auto *Bytes = dyn_cast<ConstantInt>(Call->getArgOperand(2));
      auto *Alignment = dyn_cast<ConstantInt>(Call->getArgOperand(3));
      if (!Bytes || Bytes->isZero() || Bytes->getZExtValue() > UINT32_MAX || !Alignment ||
          !isPowerOf2_64(Alignment->getZExtValue()) || Alignment->getZExtValue() > Value::MaximumAlignment)
        reject("transfer width and alignment must be valid constants after inlining");
      Calls.push_back(Call);
    }
    auto Arch = M.getTargetTriple().getArch();
    if (!Calls.empty() && Arch != Triple::nvptx64 && Arch != Triple::amdgpu)
      reject("requires a CUDA or HIP global address space");

    MDBuilder MD(M.getContext());
    DenseMap<Function *, MDNode *> Reads;
    for (CallInst *Call : Calls) {
      Function *F = Call->getFunction();
      MDNode *&List = Reads[F];
      if (!List) {
        auto *Domain = MD.createAnonymousAliasScopeDomain("Clumsy kernel input reads");
        List = MDNode::get(M.getContext(), MD.createAnonymousAliasScope(Domain));
        IRBuilder<> Entry(&*F->getEntryBlock().getFirstInsertionPt());
        Entry.CreateNoAliasScopeDeclaration(List);
      }
      IRBuilder<> B(Call);
      auto Bytes = cast<ConstantInt>(Call->getArgOperand(2))->getZExtValue();
      auto Alignment = cast<ConstantInt>(Call->getArgOperand(3))->getZExtValue();
      Value *Source = B.CreateAddrSpaceCast(Call->getArgOperand(1), PointerType::get(M.getContext(), 1));
      LoadInst *Read = B.CreateAlignedLoad(representation(M.getContext(), Bytes), Source, Align(Alignment));
      StoreInst *Result = B.CreateAlignedStore(Read, Call->getArgOperand(0), Align(1));
      // A call-level fact concerns both effects and remains true of each effect.
      for (Instruction *I : {static_cast<Instruction *>(Read), static_cast<Instruction *>(Result)}) {
        I->setMetadata(LLVMContext::MD_alias_scope, Call->getMetadata(LLVMContext::MD_alias_scope));
        I->setMetadata(LLVMContext::MD_noalias, Call->getMetadata(LLVMContext::MD_noalias));
      }
      addScope(*Read, LLVMContext::MD_alias_scope, List);
      Call->eraseFromParent();
    }
    for (auto [F, List] : Reads)
      for (Instruction &I : instructions(*F))
        // A store always writes its location. A mixed read/write call or failed
        // cmpxchg may read a protected input, so neither receives this fact.
        // All input readers share one scope; copies may alias each other.
        if (isa<StoreInst>(I)) addScope(I, LLVMContext::MD_noalias, List);

    Marker->eraseFromParent();
    return PreservedAnalyses::none();
  }
};

inline void registerReadOnlyInputs(PassBuilder &PB) {
  PB.registerPipelineParsingCallback([](StringRef Name, ModulePassManager &MPM,
                                        ArrayRef<PassBuilder::PipelineElement> Inner) {
    if (Name != "clumsy-noalias") return false;
    if (!Inner.empty()) report_fatal_error("clumsy-noalias accepts no inner pipeline");
    MPM.addPass(ReadOnlyInputs());
    return true;
  });
  // After ordinary inlining, before loop/vector optimization. The last hook
  // also consumes markers in O0 pipelines, which have no early optimizer.
  PB.registerOptimizerEarlyEPCallback([](ModulePassManager &MPM, OptimizationLevel, ThinOrFullLTOPhase) {
    MPM.addPass(ReadOnlyInputs());
  });
  PB.registerOptimizerLastEPCallback([](ModulePassManager &MPM, OptimizationLevel, ThinOrFullLTOPhase) {
    MPM.addPass(ReadOnlyInputs());
  });
}
} // namespace clumsy
#endif
