// LLVM 23 lowering for Clumsy's logical Vulkan shader profile.
// Rust objects are optimized under their original little-endian pointer-32
// layout. Resource pointers are then inferred and scalar accesses become U32
// word operations. No native address bits are transported to the shader.
// A resource is a storage binding or a workgroup variable; both hold U32 words.
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/DomConditionCache.h"
#include "llvm/Analysis/InstSimplifyFolder.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/IntrinsicsWebAssembly.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include <optional>
#include <string>

using namespace llvm;

namespace {
constexpr unsigned StorageAddressSpace = 11;
// LLVM's SPIR-V backend encodes this address space as the Workgroup storage class.
constexpr unsigned WorkgroupAddressSpace = 3;
// Compute's atomic markers end in these two selector codes. The codes are
// those of clumsy-compute/src/memory/atomic/codes.rs.
constexpr uint64_t AtomicScopeBlock = 0;
constexpr uint64_t AtomicScopeDevice = 1;

enum class AtomicForm { Load, Store, Rmw };

// The optional device capabilities a record can be lowered for, one bit each.
// A record lowered for none is the portable one: U32 and F32 values alone,
// and no subgroup operation. Compute's `spirv::Native` names, by the same
// codes, those a donor asks about.
constexpr unsigned NativeFloat16 = 0;
constexpr unsigned NativeInt64 = 1;
constexpr unsigned NativeSubgroup = 2;
constexpr unsigned NativeFloat64 = 3;
constexpr unsigned NativeDot4 = 4;
constexpr unsigned NativeCount = 5;

// #[kernel] emits these retained constants beside its generated wrappers.
// Decode their values through LLVM's data layout, including Rust's byte-array
// spelling of constant aggregates. Ordinary exported helpers are not entries.
struct Discover : PassInfoMixin<Discover> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    json::Array Entries;
    SmallPtrSet<GlobalVariable *, 16> Registrations;
    for (GlobalVariable &G : M.globals()) {
      StringRef Name = G.getName();
      bool Excluded = Name.consume_front("__clumsy_spirv_excluded_");
      if (!Excluded && !Name.consume_front("__clumsy_spirv_entry_")) continue;
      Registrations.insert(&G);
      auto Invalid = [&](const Twine &Reason) {
        report_fatal_error("Clumsy shader registration " + G.getName() + ": " + Reason, false);
      };
      if (!G.isConstant() || !G.hasDefinitiveInitializer())
        Invalid("expected a constant initializer");
      uint64_t Bytes = DL.getTypeAllocSize(G.getValueType()).getFixedValue();
      auto Read = [&](Type *Ty, uint64_t At) -> uint64_t {
        auto *Value = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(
            G.getInitializer(), Ty, APInt(32, At), DL));
        if (!Value) Invalid("initializer does not contain constant data");
        return Value->getZExtValue();
      };
      json::Object Entry{{"entry", Name.str()}};
      if (Excluded) {
        if (!Bytes) Invalid("exclusion has no reason");
        std::string Reason;
        for (uint64_t At = 0; At < Bytes; ++At)
          Reason.push_back(char(Read(Type::getInt8Ty(M.getContext()), At)));
        Entry["exclusion"] = std::move(Reason);
      } else {
        auto *F = M.getFunction(Name);
        if (!F || F->isDeclaration() || !F->arg_empty() || !F->getReturnType()->isVoidTy())
          Invalid("expected its defined zero-argument void wrapper");
        if (Bytes != 20) Invalid("expected five U32 registration words");
        Type *Word = Type::getInt32Ty(M.getContext());
        if (Read(Word, 0) != 1) Invalid("unknown registration version");
        uint64_t Bindings = Read(Word, 4);
        if (Bindings != UINT32_MAX) Entry["bindings"] = int64_t(Bindings);
        json::Array Size;
        for (unsigned Axis = 0; Axis < 3; ++Axis)
          Size.push_back(int64_t(Read(Word, 8 + Axis * 4)));
        Entry["workgroup_size"] = std::move(Size);
      }
      Entries.push_back(std::move(Entry));
    }
    outs() << formatv("{0:2}", json::Value(std::move(Entries))) << '\n';
    // Retention is needed only until discovery. Registration data is not
    // shader storage and must not keep unrelated exports alive in each entry.
    removeFromUsedLists(M, [&](Constant *C) {
      return Registrations.contains(dyn_cast<GlobalVariable>(C->stripPointerCasts()));
    });
    for (GlobalVariable *G : Registrations) {
      G->removeDeadConstantUsers();
      if (!G->use_empty())
        report_fatal_error("Clumsy shader registration is used by executable code", false);
      G->eraseFromParent();
    }
    // Fat LTO names anonymous constants after the entire donor. Adding an
    // unrelated export changes both that name and its GUID. Restore anonymity
    // before selective linking so the cache hashes exactly what we optimize,
    // including the initializer and every reference to it.
    for (GlobalVariable &G : M.globals()) {
      if (G.hasPrivateLinkage() && G.hasGlobalUnnamedAddr() && G.isConstant() &&
          G.getName().starts_with("anon.")) {
        G.setName("");
        G.setMetadata(LLVMContext::MD_unique_id, nullptr);
      }
    }
    return PreservedAnalyses::none();
  }
};

bool has(uint32_t Native, unsigned Feature) { return Native >> Feature & 1; }

// The capabilities named by a pass written as `Pass` or `Pass<native=a;b>`;
// nothing when the text is another pass or names an unknown capability.
std::optional<uint32_t> nativeOf(StringRef Name, StringRef Pass) {
  if (!Name.consume_front(Pass)) return std::nullopt;
  if (Name.empty()) return 0;
  if (!Name.consume_front("<native=") || !Name.consume_back(">"))
    return std::nullopt;
  uint32_t Native = 0;
  SmallVector<StringRef, NativeCount> Features;
  Name.split(Features, ';', -1, false);
  for (StringRef Feature : Features) {
    auto Code = StringSwitch<std::optional<unsigned>>(Feature)
        .Case("float16", NativeFloat16)
        .Case("int64", NativeInt64)
        .Case("subgroup", NativeSubgroup)
        .Case("float64", NativeFloat64)
        .Case("dot4", NativeDot4)
        .Default(std::nullopt);
    if (!Code) return std::nullopt;
    Native |= 1u << *Code;
  }
  return Native;
}

// The form of a Compute atomic marker call, with or without the resource
// suffix the access stage appends once it has resolved the pointer.
std::optional<AtomicForm> atomicForm(const Instruction &I, StringRef Suffix) {
  auto *Call = dyn_cast<CallInst>(&I);
  Function *Callee = Call ? Call->getCalledFunction() : nullptr;
  if (!Callee) return std::nullopt;
  StringRef Name = Callee->getName();
  if (!Name.consume_front("__clumsy_spv_atomic_") || !Name.consume_back(Suffix))
    return std::nullopt;
  return StringSwitch<std::optional<AtomicForm>>(Name)
      .Case("load", AtomicForm::Load)
      .Case("store", AtomicForm::Store)
      .Case("rmw", AtomicForm::Rmw)
      .Default(std::nullopt);
}

// A rejection is not an LLVM bug: report it and exit with status 1, without a
// crash trace or a core dump.
[[noreturn]] void fail(const Instruction &I, const Twine &Why) {
  std::string Detail;
  raw_string_ostream Stream(Detail);
  I.print(Stream);
  reportFatalUsageError(Twine("Clumsy SPIR-V in @") + I.getFunction()->getName() +
                        ": " + Why + "\n" + Detail);
}

void checkLayout(Module &M) {
  const DataLayout &DL = M.getDataLayout();
  if (!DL.isLittleEndian() || DL.getPointerSizeInBits(0) != 32 ||
      DL.getIndexSizeInBits(0) != 32 ||
      DL.getPointerSizeInBits(StorageAddressSpace) != 32 ||
      DL.getIndexSizeInBits(StorageAddressSpace) != 32 ||
      DL.getPointerSizeInBits(WorkgroupAddressSpace) != 32 ||
      DL.getIndexSizeInBits(WorkgroupAddressSpace) != 32)
    reportFatalUsageError("Clumsy SPIR-V requires the little-endian Rust pointer-32 "
                          "DataLayout through argument and memory lowering");
}

TargetExtType *bufferType(LLVMContext &C, bool Writable) {
  return TargetExtType::get(C, "spirv.VulkanBuffer",
                           {ArrayType::get(Type::getInt32Ty(C), 0)},
                           {12, unsigned(Writable)});
}

bool isBufferType(Type *Ty) {
  return Ty == bufferType(Ty->getContext(), false) ||
         Ty == bufferType(Ty->getContext(), true);
}

// A workgroup variable made for one shared-memory declaration: whole U32 words.
bool isWorkgroupStorage(const GlobalVariable &G) {
  auto *Ty = dyn_cast<ArrayType>(G.getValueType());
  return G.getAddressSpace() == WorkgroupAddressSpace && Ty &&
         Ty->getElementType()->isIntegerTy(32);
}

// The value a pointer was derived from, and the GEPs applied on the way.
struct Origin {
  Value *Root;
  SmallVector<GEPOperator *, 4> Geps;
};

Origin origin(Value *Pointer, bool AllowCasts) {
  Origin O{Pointer, {}};
  for (;;) {
    if (auto *GEP = dyn_cast<GEPOperator>(O.Root)) {
      O.Geps.push_back(GEP);
      O.Root = GEP->getPointerOperand();
    } else if (auto *Cast = dyn_cast<BitCastOperator>(O.Root)) {
      O.Root = Cast->getOperand(0);
    } else if (auto *Cast = dyn_cast<AddrSpaceCastOperator>(O.Root);
               Cast && AllowCasts) {
      O.Root = Cast->getOperand(0);
    } else {
      return O;
    }
  }
}

// GEPs contribute signed byte displacements according to the donor DataLayout,
// including typed GEP scales.
Value *displacement(const Origin &O, IRBuilder<InstSimplifyFolder> &B,
                    const DataLayout &DL, Instruction &At) {
  Value *Bytes = B.getInt32(0);
  for (GEPOperator *GEP : O.Geps) {
    SmallMapVector<Value *, APInt, 4> Variables;
    APInt Constant(32, 0);
    if (!GEP->collectOffset(DL, 32, Variables, Constant))
      fail(At, "scalable GEP offsets are not supported");
    Bytes = B.CreateAdd(Bytes, ConstantInt::get(B.getInt32Ty(), Constant));
    for (auto &[Variable, Scale] : Variables) {
      Value *Index = B.CreateSExtOrTrunc(Variable, B.getInt32Ty());
      Bytes = B.CreateAdd(Bytes, B.CreateMul(
          Index, ConstantInt::get(B.getInt32Ty(), Scale)));
    }
  }
  return Bytes;
}

// The base index is in physical U32 words; Bytes is the signed displacement
// from it, as GEP offsets are signed. A root can sit inside its binding, so a
// negative displacement may be valid, and none needs a proof; keeping the
// access inside the binding is the caller's obligation.
struct Address {
  IntrinsicInst *Resource;
  Value *Bytes;
};

// The word of a storage access: its absolute byte offset shifted right
// logically, exact for any word of a binding below 4 GiB whatever the sign of
// Bytes. Naga translates an arithmetic shift of a U32 value into WGSL's
// logical one, so only logical shifts are emitted.
Value *storageWord(IRBuilder<InstSimplifyFolder> &B, Value *BaseWord, Value *Bytes) {
  return B.CreateLShr(B.CreateAdd(B.CreateShl(BaseWord, B.getInt32(2)), Bytes),
                      B.getInt32(2), "clumsy.word");
}

std::optional<Address> address(Value *Pointer, IRBuilder<InstSimplifyFolder> &B,
                               const DataLayout &DL, Instruction &At,
                               bool AllowCasts) {
  Origin O = origin(Pointer, AllowCasts);
  auto *Resource = dyn_cast<IntrinsicInst>(O.Root);
  if (!Resource || Resource->getIntrinsicID() != Intrinsic::spv_resource_getpointer)
    return std::nullopt;
  if (!isBufferType(Resource->getArgOperand(0)->getType()) ||
      !Resource->getArgOperand(1)->getType()->isIntegerTy(32))
    fail(At, "resource access requires a U32 StorageBuffer and 32-bit index");
  return Address{Resource, displacement(O, B, DL, At)};
}

bool calls(const Instruction &I, StringRef Name) {
  auto *Call = dyn_cast<CallInst>(&I);
  return Call && Call->getCalledFunction() && Call->getCalledFunction()->getName() == Name;
}

bool sharedMatrixAccess(const Instruction &I) {
  return calls(I, "__clumsy_matrix_store") || calls(I, "__clumsy_matrix_load_shared_a") ||
         calls(I, "__clumsy_matrix_load_shared_b");
}

// Bytes is the displacement from the first word of the variable.
struct WorkgroupAddress {
  GlobalVariable *Storage;
  Value *Bytes;
};

std::optional<WorkgroupAddress> workgroupAddress(
    Value *Pointer, IRBuilder<InstSimplifyFolder> &B, const DataLayout &DL,
    Instruction &At, bool AllowCasts) {
  Origin O = origin(Pointer, AllowCasts);
  auto *Storage = dyn_cast<GlobalVariable>(O.Root);
  if (!Storage || !isWorkgroupStorage(*Storage)) return std::nullopt;
  return WorkgroupAddress{Storage, displacement(O, B, DL, At)};
}

// Compute's marker for an index held below a constant count.
const char *const IndexBound = "__clumsy_spv_index_below";

// Once a final memory access has one workgroup root, its unsafe IO contract
// requires the complete value to lie in that allocation. Intermediate cursors
// may wrap; only their final modular displacement is used. Do not demand an
// optimizer range proof or clamp an unknown index. Reject a statically known
// invalid extent without claiming a runtime bounds check.
void checkWorkgroupExtent(GlobalVariable &Storage, Value *Bytes, unsigned Width,
                          const DataLayout &DL, Instruction &At) {
  uint64_t Size = DL.getTypeAllocSize(Storage.getValueType()).getFixedValue();
  auto *Offset = dyn_cast<ConstantInt>(Bytes);
  if (Width > Size || (Offset && Offset->getValue().ugt(Size - Width)))
    fail(At, "workgroup access exceeds its declaration");
}

// Donor scalar replacement can carry a copied pointer in an integer and fold
// a later GEP into integer addition. Recover only pointer-width transport and
// byte displacement from a known resource. An integer address without that
// provenance, a lossy cast, or arithmetic combining two addresses stays illegal.
bool restoreResourcePointerChoices(Module &M) {
  const DataLayout &DL = M.getDataLayout();
  SmallVector<IntToPtrInst *, 8> Choices;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *Cast = dyn_cast<IntToPtrInst>(&I)) Choices.push_back(Cast);
  auto HasStorageRoot = [](Value *Pointer) {
    auto *Root = dyn_cast<IntrinsicInst>(origin(Pointer, true).Root);
    return Root && Root->getIntrinsicID() == Intrinsic::spv_resource_getpointer &&
           Root->getType()->getPointerAddressSpace() == StorageAddressSpace &&
           Root->arg_size() == 2 && isBufferType(Root->getArgOperand(0)->getType()) &&
           Root->getArgOperand(1)->getType()->isIntegerTy(32);
  };
  bool Changed = false;
  for (IntToPtrInst *Cast : Choices) {
    auto *Pointer = dyn_cast<PointerType>(Cast->getType());
    if (!Pointer || DL.isNonIntegralPointerType(Pointer) ||
        !Cast->getOperand(0)->getType()->isIntegerTy(
            DL.getPointerSizeInBits(Pointer->getAddressSpace())))
      continue;
    // Validate before emitting any replacement. The admitted integer graph is
    // acyclic; pointer PHIs are handled separately after address inference.
    SmallPtrSet<Value *, 16> Active;
    DenseMap<Value *, bool> Valid;
    auto ContainsAddress = [&](auto &&Self, Value *V,
                               SmallPtrSetImpl<Value *> &Seen) -> bool {
      if (!Seen.insert(V).second) return false;
      if (isa<PtrToIntOperator>(V)) return true;
      if (auto *I = dyn_cast<Instruction>(V))
        for (Value *Operand : I->operands())
          if (Operand->getType()->isIntegerTy() && Self(Self, Operand, Seen))
            return true;
      return false;
    };
    auto IsOffset = [&](Value *V) {
      SmallPtrSet<Value *, 16> Seen;
      return !ContainsAddress(ContainsAddress, V, Seen);
    };
    auto Check = [&](auto &&Self, Value *V) -> bool {
      if (auto It = Valid.find(V); It != Valid.end()) return It->second;
      if (V->getType() != Cast->getOperand(0)->getType() || !Active.insert(V).second)
        return false;
      bool Good = false;
      if (auto *Bits = dyn_cast<PtrToIntInst>(V)) {
        Good = Bits->getPointerOperand()->getType() == Pointer &&
               HasStorageRoot(Bits->getPointerOperand());
      } else if (auto *Choice = dyn_cast<SelectInst>(V)) {
        Good = Choice->getCondition()->getType()->isIntegerTy(1) &&
               Self(Self, Choice->getTrueValue()) && Self(Self, Choice->getFalseValue());
      } else if (auto *Op = dyn_cast<BinaryOperator>(V)) {
        if (Op->getOpcode() == Instruction::Add)
          Good = (Self(Self, Op->getOperand(0)) && IsOffset(Op->getOperand(1))) ||
                 (IsOffset(Op->getOperand(0)) && Self(Self, Op->getOperand(1)));
        else if (Op->getOpcode() == Instruction::Sub)
          Good = Self(Self, Op->getOperand(0)) && IsOffset(Op->getOperand(1));
      }
      Active.erase(V);
      Valid[V] = Good;
      return Good;
    };
    if (!Check(Check, Cast->getOperand(0))) continue;
    DenseMap<Value *, Value *> RestoredValues;
    auto Restore = [&](auto &&Self, Value *V) -> Value * {
      if (auto It = RestoredValues.find(V); It != RestoredValues.end()) return It->second;
      if (auto *Bits = dyn_cast<PtrToIntInst>(V)) return Bits->getPointerOperand();
      auto *I = cast<Instruction>(V);
      IRBuilder<InstSimplifyFolder> B(I->getContext(), InstSimplifyFolder(DL));
      B.SetInsertPoint(I);
      Value *Result;
      if (auto *Choice = dyn_cast<SelectInst>(I)) {
        Result = B.CreateSelect(Choice->getCondition(), Self(Self, Choice->getTrueValue()),
                                 Self(Self, Choice->getFalseValue()));
      } else {
        auto *Op = cast<BinaryOperator>(I);
        unsigned Base = Valid.lookup(Op->getOperand(0)) ? 0 : 1;
        Value *Bytes = Op->getOperand(1 - Base);
        if (Op->getOpcode() == Instruction::Sub) Bytes = B.CreateNeg(Bytes);
        Result = B.CreateGEP(B.getInt8Ty(), Self(Self, Op->getOperand(Base)), Bytes);
      }
      RestoredValues[V] = Result;
      return Result;
    };
    Value *Restored = Restore(Restore, Cast->getOperand(0));
    Cast->replaceAllUsesWith(Restored);
    Cast->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

Value *resourceByteOffset(Value *Pointer, Instruction &At);

struct Prepare : PassInfoMixin<Prepare> {
  uint32_t Native;
  explicit Prepare(uint32_t Native) : Native(Native) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    checkLayout(M);
    SmallVector<CallInst *, 8> Roots, Shared, Alignments, PacketOffsets, Truncations, Natives, Bounds;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *Call = dyn_cast<CallInst>(&I))
          if (Function *Callee = Call->getCalledFunction()) {
            if (Callee->getName() == "__clumsy_spv_storage_ptr") Roots.push_back(Call);
            if (Callee->getName() == "__clumsy_spv_workgroup_ptr") Shared.push_back(Call);
            if (Callee->getName() == "__clumsy_spv_is_aligned") Alignments.push_back(Call);
            if (Callee->getName() == "__clumsy_spv_packet_offset") PacketOffsets.push_back(Call);
            if (Callee->getName() == "__clumsy_spv_native") Natives.push_back(Call);
            if (Callee->getName() == IndexBound) Bounds.push_back(Call);
            if (Callee->getIntrinsicID() == Intrinsic::wasm_trunc_signed ||
                Callee->getIntrinsicID() == Intrinsic::wasm_trunc_unsigned)
              Truncations.push_back(Call);
          }
    // One donor serves every record of an entry. Each use asks whether this
    // record was lowered for a capability, and the optimization that follows
    // removes the side not taken.
    for (CallInst *Call : Natives) {
      if (Call->arg_size() != 1 || !Call->getType()->isIntegerTy(1) ||
          !Call->getArgOperand(0)->getType()->isIntegerTy(32))
        fail(*Call, "invalid native capability marker signature");
      auto *Feature = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Feature || Feature->getZExtValue() >= NativeCount)
        fail(*Call, "native capability must be a constant, known code after inlining");
      Call->replaceAllUsesWith(ConstantInt::getBool(
          M.getContext(), has(Native, Feature->getZExtValue())));
      Call->eraseFromParent();
    }
    // An index bound stays a call until the access stage has resolved the
    // addresses it guards. As arithmetic the optimizer drops it wherever it
    // is redundant, and a later rewrite can lose the fact that made it so,
    // leaving the address without the range it is proven by.
    for (CallInst *Call : Bounds) {
      if (Call->arg_size() != 2 || !Call->getType()->isIntegerTy(32) ||
          !Call->getArgOperand(0)->getType()->isIntegerTy(32) ||
          !Call->getArgOperand(1)->getType()->isIntegerTy(32))
        fail(*Call, "invalid index bound marker signature");
      auto *Count = dyn_cast<ConstantInt>(Call->getArgOperand(1));
      if (!Count || Count->isZero())
        fail(*Call, "an index bound must be a nonzero constant after inlining");
      // Known bits read the attribute and lazy value ranges the metadata;
      // an address behind a phi is only within reach of the second.
      Call->addRangeRetAttr(ConstantRange(APInt(32, 0), Count->getValue()));
      Call->setMetadata(LLVMContext::MD_range,
                        MDBuilder(M.getContext())
                            .createRange(APInt(32, 0), Count->getValue()));
      Function *Marker = Call->getCalledFunction();
      Marker->setDoesNotAccessMemory();
      Marker->setDoesNotThrow();
      Marker->setWillReturn();
    }
    // rustc writes a WASM donor's unchecked float-to-integer cast with the
    // trapping WASM instruction, which has no shader form. Rust leaves the
    // cast undefined out of range, so LLVM's conversion keeps its meaning.
    for (CallInst *Call : Truncations) {
      IRBuilder<> B(Call);
      Value *Converted =
          Call->getIntrinsicID() == Intrinsic::wasm_trunc_signed
              ? B.CreateFPToSI(Call->getArgOperand(0), Call->getType())
              : B.CreateFPToUI(Call->getArgOperand(0), Call->getType());
      Converted->takeName(Call);
      Call->replaceAllUsesWith(Converted);
      Call->eraseFromParent();
    }
    SmallMapVector<uint64_t, bool, 8> BindingModes;
    for (CallInst *Call : Roots) {
      if (Call->arg_size() != 3 || !Call->getType()->isPointerTy() ||
          Call->getType()->getPointerAddressSpace() != 0 ||
          !Call->getArgOperand(0)->getType()->isIntegerTy(32) ||
          !Call->getArgOperand(1)->getType()->isIntegerTy(32) ||
          !Call->getArgOperand(2)->getType()->isIntegerTy(32))
        fail(*Call, "invalid storage pointer marker signature");
      auto *Binding = dyn_cast<ConstantInt>(Call->getArgOperand(0));
      if (!Binding)
        fail(*Call, "storage binding must be constant after inlining");
      auto *Mode = dyn_cast<ConstantInt>(Call->getArgOperand(2));
      if (!Mode || Mode->getZExtValue() > 1)
        fail(*Call, "storage access must be constant read-only or read-write");
      bool Writable = Mode->isOne();
      auto [Existing, Inserted] =
          BindingModes.insert({Binding->getZExtValue(), Writable});
      if (!Inserted && Existing->second != Writable)
        fail(*Call, "storage binding has conflicting access declarations");
      IRBuilder<> B(Call);
      auto *HandleType = bufferType(M.getContext(), Writable);
      Function *Handle = Intrinsic::getOrInsertDeclaration(
          &M, Intrinsic::spv_resource_handlefrombinding, {HandleType});
      Function *GetPointer = Intrinsic::getOrInsertDeclaration(
          &M, Intrinsic::spv_resource_getpointer,
          {PointerType::get(M.getContext(), StorageAddressSpace), HandleType,
           B.getInt32Ty()});
      std::string Symbol = "__clumsy_spv_binding_name_" +
                           std::to_string(Binding->getZExtValue());
      GlobalVariable *Name = M.getGlobalVariable(Symbol, true);
      if (!Name)
        Name = B.CreateGlobalString("clumsy_binding_" +
                                   std::to_string(Binding->getZExtValue()), Symbol);
      Value *Resource = B.CreateCall(Handle, {B.getInt32(0), Binding,
          B.getInt32(1), B.getInt32(0), Name}, "clumsy.resource");
      Value *Offset = Call->getArgOperand(1);
      Value *Word = B.CreateLShr(Offset, B.getInt32(2));
      Value *Pointer = B.CreateCall(GetPointer, {Resource, Word}, "clumsy.storage");
      // Packet offsets are unsigned. Keep the whole-word part in the resource
      // index, so only the bounded byte lane enters Rust pointer arithmetic.
      Pointer = B.CreateGEP(B.getInt8Ty(), Pointer,
                            B.CreateAnd(Offset, B.getInt32(3)));
      Value *RustPointer = B.CreateAddrSpaceCast(Pointer, Call->getType());
      Call->replaceAllUsesWith(RustPointer);
      Call->eraseFromParent();
    }
    // Rust statics in generic functions keep one identity, so the site alone
    // does not name a declaration: each extent at a site gets its own variable,
    // and repeated uses of one extent alias it.
    SmallMapVector<std::pair<GlobalVariable *, uint64_t>, GlobalVariable *, 4> Variables;
    for (CallInst *Call : Shared) {
      if (Call->arg_size() != 2 || !Call->getType()->isPointerTy() ||
          Call->getType()->getPointerAddressSpace() != 0 ||
          !Call->getArgOperand(0)->getType()->isPointerTy() ||
          !Call->getArgOperand(1)->getType()->isIntegerTy(32))
        fail(*Call, "invalid workgroup memory marker signature");
      auto *Site = dyn_cast<GlobalVariable>(Call->getArgOperand(0)->stripPointerCasts());
      auto *Bytes = dyn_cast<ConstantInt>(Call->getArgOperand(1));
      if (!Site || !Bytes || Bytes->isZero())
        fail(*Call, "workgroup memory needs a static site and a constant nonzero "
                    "extent after inlining");
      GlobalVariable *&Storage = Variables[{Site, Bytes->getZExtValue()}];
      if (!Storage) {
        auto *Ty = ArrayType::get(Type::getInt32Ty(M.getContext()),
                                  divideCeil(Bytes->getZExtValue(), 4));
        // Workgroup variables take no initializer in this profile. External
        // linkage lasts until the legalize stage internalizes the module: LLVM
        // reasons about a local global as one thread's private memory, so the
        // optimizer would split the array into scalars and, because the
        // barrier intrinsic is nosync, move loads across a barrier.
        Storage = new GlobalVariable(
            M, Ty, false, GlobalValue::ExternalLinkage, PoisonValue::get(Ty),
            "clumsy_workgroup_" + std::to_string(Variables.size() - 1), nullptr,
            GlobalValue::NotThreadLocal, WorkgroupAddressSpace);
        Storage->setAlignment(Align(4));
      }
      Call->replaceAllUsesWith(ConstantExpr::getAddrSpaceCast(Storage, Call->getType()));
      Call->eraseFromParent();
    }
    bool RestoredChoices = restoreResourcePointerChoices(M);
    for (CallInst *Call : PacketOffsets) {
      if (Call->arg_size() != 2 || !Call->getType()->isIntegerTy(32) ||
          !Call->getArgOperand(0)->getType()->isPointerTy() ||
          !Call->getArgOperand(1)->getType()->isIntegerTy(32))
        fail(*Call, "invalid packet offset marker signature");
      if (auto *Width = dyn_cast<ConstantInt>(Call->getArgOperand(1));
          Width && !Width->getValue().isPowerOf2())
        fail(*Call, "packet width must be a nonzero power of two");
      IRBuilder<InstSimplifyFolder> B(M.getContext(), InstSimplifyFolder(M.getDataLayout()));
      B.SetInsertPoint(Call);
      Value *Bytes = resourceByteOffset(Call->getArgOperand(0), *Call);
      if (!Bytes)
        if (auto A = workgroupAddress(Call->getArgOperand(0), B, M.getDataLayout(), *Call, true))
          Bytes = A->Bytes;
      if (!Bytes) fail(*Call, "packet offset requires a known logical resource");
      Call->replaceAllUsesWith(B.CreateAnd(Bytes, B.CreateSub(Call->getArgOperand(1), B.getInt32(1))));
      Call->eraseFromParent();
    }
    for (CallInst *Call : Alignments) {
      if (Call->arg_size() != 2 || !Call->getType()->isIntegerTy(1) ||
          !Call->getArgOperand(0)->getType()->isPointerTy() ||
          !Call->getArgOperand(1)->getType()->isIntegerTy(32))
        fail(*Call, "invalid alignment marker signature");
      IRBuilder<InstSimplifyFolder> B(M.getContext(),
                                    InstSimplifyFolder(M.getDataLayout()));
      B.SetInsertPoint(Call);
      Value *Aligned = B.getFalse();
      auto *Alignment = dyn_cast<ConstantInt>(Call->getArgOperand(1));
      // MemoryInfo certifies a guarantee, so false is conservative. Resource
      // bases promise four bytes; larger alignments need a stronger host ABI.
      if (Alignment && Alignment->getValue().isPowerOf2() &&
          Alignment->getZExtValue() <= 4) {
        Value *Bytes = nullptr;
        if (auto A = address(Call->getArgOperand(0), B, M.getDataLayout(),
                             *Call, true))
          Bytes = A->Bytes;
        else if (auto A = workgroupAddress(Call->getArgOperand(0), B,
                                           M.getDataLayout(), *Call, true))
          Bytes = A->Bytes;
        if (Bytes)
          Aligned = B.CreateICmpEQ(
              B.CreateAnd(Bytes, B.getInt32(Alignment->getZExtValue() - 1)),
              B.getInt32(0));
      }
      Call->replaceAllUsesWith(Aligned);
      Call->eraseFromParent();
    }
    return Roots.empty() && Shared.empty() && Alignments.empty() && PacketOffsets.empty() &&
                   Truncations.empty() && Natives.empty() && Bounds.empty() && !RestoredChoices
               ? PreservedAnalyses::all()
               : PreservedAnalyses::none();
  }
};

// A resource word as the scalar an access reads: an integer keeps its low
// bits, and a float takes the bits of its own width.
Value *fromWord(IRBuilder<InstSimplifyFolder> &B, Value *Word, Type *Ty) {
  if (!Ty->isFloatingPointTy()) return B.CreateTruncOrBitCast(Word, Ty);
  Type *Bits = B.getIntNTy(Ty->getPrimitiveSizeInBits().getFixedValue());
  return B.CreateBitCast(B.CreateTruncOrBitCast(Word, Bits), Ty);
}

// The scalar an access writes, as the low bits of a resource word.
Value *toWord(IRBuilder<InstSimplifyFolder> &B, Value *Scalar) {
  Type *Ty = Scalar->getType();
  if (Ty->isFloatingPointTy())
    Scalar = B.CreateBitCast(
        Scalar, B.getIntNTy(Ty->getPrimitiveSizeInBits().getFixedValue()));
  return B.CreateZExtOrTrunc(Scalar, B.getInt32Ty());
}

// Marks an access that SelectedAccesses placed in the arm of a branch.
const char *const ChosenAccess = "clumsy.chosen-access";

// A pointer select makes one choice, even for an undef condition. Reuse that
// choice for the scalar identity and offset, and freeze before turning a select
// into a branch: branching directly on undef would introduce undefined behavior.
Value *heldChoice(SelectInst &Choice) {
  Value *Condition = Choice.getCondition();
  if (!isa<FreezeInst>(Condition)) {
    IRBuilder<> B(&Choice);
    Condition = B.CreateFreeze(Condition, "clumsy.choice");
    Choice.setCondition(Condition);
  }
  return Condition;
}

enum class ChoiceRoots { Resource, Private };

// Finite root identity and byte offset cross a control-flow merge as scalar
// SSA. Resource descriptors can be recreated; private roots retain the identity
// of their static entry-block allocation. No payload is read here.
class PointerChoices {
  const DataLayout &DL;
  ChoiceRoots Kind;
  bool AllowCasts;
  enum State { Active, Valid, Invalid };
  DenseMap<Value *, State> Checked;
  SmallVector<Instruction *, 4> Roots;
  struct Position { Value *Tag; Value *Bytes; };
  DenseMap<Value *, Position> Positions;

  static IntrinsicInst *descriptor(Value *V) {
    auto *Root = dyn_cast<IntrinsicInst>(V);
    if (!Root || Root->getIntrinsicID() != Intrinsic::spv_resource_getpointer ||
        Root->getType()->getPointerAddressSpace() != StorageAddressSpace ||
        !isBufferType(Root->getArgOperand(0)->getType()) ||
        !Root->getArgOperand(1)->getType()->isIntegerTy(32)) return nullptr;
    auto *Handle = dyn_cast<IntrinsicInst>(Root->getArgOperand(0));
    if (!Handle || Handle->getIntrinsicID() != Intrinsic::spv_resource_handlefrombinding)
      return nullptr;
    for (Value *Operand : Handle->args())
      if (!isa<Constant>(Operand)) return nullptr;
    return Handle;
  }

  Instruction *root(Value *V) const {
    if (Kind == ChoiceRoots::Resource) return descriptor(V);
    auto *A = dyn_cast<AllocaInst>(V);
    return A && A->isStaticAlloca() && !A->isArrayAllocation() &&
           A->getAddressSpace() == 0 ? A : nullptr;
  }

  unsigned identity(Instruction *Root) {
    for (unsigned N = 0; N != Roots.size(); ++N) {
      if (Roots[N] == Root) return N;
      if (Kind == ChoiceRoots::Resource) {
        auto *Handle = cast<IntrinsicInst>(Root);
        auto *Other = cast<IntrinsicInst>(Roots[N]);
        if (Other->getCalledFunction() == Handle->getCalledFunction() &&
            std::equal(Other->arg_begin(), Other->arg_end(), Handle->arg_begin()))
          return N;
      }
    }
    Roots.push_back(Root);
    return Roots.size() - 1;
  }

  bool check(Value *Pointer) {
    if (auto It = Checked.find(Pointer); It != Checked.end())
      return It->second == Valid ||
             (It->second == Active && Kind == ChoiceRoots::Resource);
    Checked[Pointer] = Active;
    bool Accepted = checkIncoming(Pointer);
    Checked[Pointer] = Accepted ? Valid : Invalid;
    return Accepted;
  }

  bool checkIncoming(Value *Pointer) {
    Origin O = origin(Pointer, AllowCasts);
    for (GEPOperator *GEP : O.Geps) {
      SmallMapVector<Value *, APInt, 4> Variables;
      APInt Constant(32, 0);
      if (!GEP->collectOffset(DL, 32, Variables, Constant)) return false;
    }
    if (Instruction *Root = root(O.Root)) {
      identity(Root);
      return true;
    }
    if (auto *Merge = dyn_cast<PHINode>(O.Root)) {
      for (Value *Incoming : Merge->incoming_values())
        if (!check(Incoming)) return false;
      return true;
    }
    if (auto *Choice = dyn_cast<SelectInst>(O.Root))
      return Choice->getCondition()->getType()->isIntegerTy(1) &&
             check(Choice->getTrueValue()) && check(Choice->getFalseValue());
    return false;
  }

  Position position(Value *Pointer) {
    if (auto It = Positions.find(Pointer); It != Positions.end()) return It->second;
    Origin O = origin(Pointer, AllowCasts);
    auto *At = cast<Instruction>(Pointer);
    IRBuilder<InstSimplifyFolder> B(At->getContext(), InstSimplifyFolder(DL));
    B.SetInsertPoint(At);
    Position P;
    if (Pointer != O.Root) {
      P = position(O.Root);
      P.Bytes = B.CreateAdd(P.Bytes, displacement(O, B, DL, *At));
    } else if (Instruction *Root = root(Pointer)) {
      P = {B.getInt32(identity(Root)), Kind == ChoiceRoots::Private ? B.getInt32(0) :
           B.CreateShl(cast<IntrinsicInst>(Pointer)->getArgOperand(1), 2)};
    } else if (auto *Merge = dyn_cast<PHINode>(Pointer)) {
      auto *Tag = B.CreatePHI(B.getInt32Ty(), Merge->getNumIncomingValues(), "clumsy.binding");
      auto *Bytes = B.CreatePHI(B.getInt32Ty(), Merge->getNumIncomingValues(), "clumsy.offset");
      P = {Tag, Bytes};
      // Publish both placeholders before walking a loop's backedge. Every
      // incoming graph was checked before either placeholder was created.
      Positions[Pointer] = P;
      for (unsigned N = 0; N != Merge->getNumIncomingValues(); ++N) {
        Position Edge = position(Merge->getIncomingValue(N));
        Tag->addIncoming(Edge.Tag, Merge->getIncomingBlock(N));
        Bytes->addIncoming(Edge.Bytes, Merge->getIncomingBlock(N));
      }
    } else {
      auto *Choice = cast<SelectInst>(Pointer);
      Position True = position(Choice->getTrueValue());
      Position False = position(Choice->getFalseValue());
      Value *Condition = heldChoice(*Choice);
      P = {B.CreateSelect(Condition, True.Tag, False.Tag),
           B.CreateSelect(Condition, True.Bytes, False.Bytes)};
    }
    Positions[Pointer] = P;
    return P;
  }

public:
  explicit PointerChoices(const DataLayout &DL, ChoiceRoots Kind,
                          bool AllowCasts = false)
      : DL(DL), Kind(Kind), AllowCasts(AllowCasts) {}

  // Private pointer cycles are deliberately unsupported. The finite loop
  // choices admitted here have static roots on every incoming edge; complete
  // object-use validation remains PrivateStorage's responsibility.
  bool accepts(Value *Pointer) { return check(Pointer) && !Roots.empty(); }

  Value *offset(Value *Pointer) {
    if (!accepts(Pointer)) return nullptr;
    return position(Pointer).Bytes;
  }

  Value *restore(PHINode &Merge) {
    if (!accepts(&Merge)) return nullptr;
    Position P = position(&Merge);
    IRBuilder<InstSimplifyFolder> B(Merge.getContext(), InstSimplifyFolder(DL));
    B.SetInsertPoint(&*Merge.getParent()->getFirstInsertionPt());
    Value *Chosen = nullptr;
    for (unsigned N = 0; N != Roots.size(); ++N) {
      Value *Pointer;
      if (Kind == ChoiceRoots::Private) {
        // An offset may be valid only for the selected object. Constructing
        // the other candidate addresses must not create inbounds poison.
        Pointer = B.CreateGEP(B.getInt8Ty(), Roots[N], P.Bytes);
      } else {
        auto *Descriptor = cast<IntrinsicInst>(Roots[N]);
        SmallVector<Value *, 5> Arguments(Descriptor->args());
        Value *Handle = B.CreateCall(Descriptor->getCalledFunction(), Arguments,
                                   "clumsy.selected.resource");
        Function *GetPointer = Intrinsic::getOrInsertDeclaration(
          Merge.getModule(), Intrinsic::spv_resource_getpointer,
          {Merge.getType(), Handle->getType(), B.getInt32Ty()});
        Pointer = B.CreateCall(GetPointer, {Handle, B.CreateLShr(P.Bytes, 2)},
                                    "clumsy.selected.storage");
        Pointer = B.CreateGEP(B.getInt8Ty(), Pointer, B.CreateAnd(P.Bytes, 3));
      }
      Chosen = Chosen ? B.CreateSelect(B.CreateICmpEQ(P.Tag, B.getInt32(N)), Pointer, Chosen)
                      : Pointer;
    }
    return Chosen;
  }
};

Value *resourceByteOffset(Value *Pointer, Instruction &At) {
  return PointerChoices(At.getModule()->getDataLayout(), ChoiceRoots::Resource, true).offset(Pointer);
}

// A kernel that reads `if c { a[i] } else { b[j] }` reaches the access stage
// as one load through a pointer chosen between the two addresses, which has
// no single resource root. The kernel touches only the chosen address, so the
// access becomes a branch on the choice with the access in each arm; reading
// both and choosing the value would touch memory the kernel did not. The
// arms' accesses are marked, since the access stage has to keep them apart.
//
// LLVM also sinks the accesses that end two paths into the block where the
// paths meet, as one access through a phi of their addresses. Addresses over
// one root differ only in their displacement, so such a phi becomes one of
// displacements over that root, which the access stage resolves.
struct SelectedAccesses : PassInfoMixin<SelectedAccesses> {
  bool PrivateOnly;
  explicit SelectedAccesses(bool PrivateOnly = false) : PrivateOnly(PrivateOnly) {}
  // The address `Merge` chooses, as a displacement from the root its incoming
  // addresses share; null where they share none or the root does not reach
  // the phi.
  static Value *sharedRoot(PHINode *Merge, const DataLayout &DL, AssumptionCache &AC,
                           Instruction &At) {
    SmallVector<Origin, 4> Origins;
    for (Value *Incoming : Merge->incoming_values()) {
      Origins.push_back(origin(Incoming, false));
      if (Origins.back().Root != Origins.front().Root) return nullptr;
    }
    if (Origins.empty()) return nullptr;
    Value *Root = Origins.front().Root;
    Function &F = *Merge->getFunction();
    // The root reaches each predecessor, which need not make it reach the
    // phi: a loop can define it after the phi's block. The stage splits
    // blocks as it goes, so the tree is this moment's.
    DominatorTree DT(F);
    if (auto *Defined = dyn_cast<Instruction>(Root); Defined && !DT.dominates(Defined, Merge))
      return nullptr;
    // What the access stage would know of a displacement: a view's offset is
    // a multiple of its element only past the branch that checked it.
    DomConditionCache Conditions;
    for (BasicBlock &BB : F)
      if (auto *Branch = dyn_cast<CondBrInst>(BB.getTerminator()))
        Conditions.registerBranch(Branch);
    LLVMContext &C = F.getContext();
    // A phi names a predecessor once for each edge from it, with one value.
    SmallMapVector<BasicBlock *, Value *, 4> Displacements;
    // The access stage reads whole words only at a displacement it can show
    // to be one of words, and a phi hides that from it. So the words every
    // incoming displacement is known to be a multiple of leave the phi as a
    // factor.
    unsigned Shift = 2;
    for (unsigned N = 0; N != Merge->getNumIncomingValues(); ++N) {
      BasicBlock *From = Merge->getIncomingBlock(N);
      if (Displacements.count(From)) continue;
      IRBuilder<InstSimplifyFolder> B(C, InstSimplifyFolder(DL));
      B.SetInsertPoint(From->getTerminator());
      Value *Bytes = displacement(Origins[N], B, DL, At);
      SimplifyQuery Query(DL, &DT, &AC, From->getTerminator());
      Query.DC = &Conditions;
      Shift = std::min(Shift, computeKnownBits(Bytes, Query).countMinTrailingZeros());
      Displacements[From] = Bytes;
    }
    auto *Units = PHINode::Create(Type::getInt32Ty(C), Merge->getNumIncomingValues(),
                                  "clumsy.merged", Merge->getIterator());
    for (auto &[From, Bytes] : Displacements) {
      IRBuilder<InstSimplifyFolder> B(C, InstSimplifyFolder(DL));
      B.SetInsertPoint(From->getTerminator());
      Bytes = B.CreateAShr(Bytes, Shift, "", true);
    }
    for (unsigned N = 0; N != Merge->getNumIncomingValues(); ++N)
      Units->addIncoming(Displacements[Merge->getIncomingBlock(N)], Merge->getIncomingBlock(N));
    IRBuilder<> B(&*Merge->getParent()->getFirstInsertionPt());
    return B.CreateGEP(Type::getInt8Ty(C), Root, B.CreateShl(Units, Shift));
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    const DataLayout &DL = F.getDataLayout();
    auto &AC = AM.getResult<AssumptionAnalysis>(F);
    SmallVector<Instruction *, 8> Work;
    for (Instruction &I : instructions(F))
      if (isa<LoadInst, StoreInst>(I)) Work.push_back(&I);
    bool Changed = false;
    while (!Work.empty()) {
      Instruction *I = Work.pop_back_val();
      auto *L = dyn_cast<LoadInst>(I);
      auto *S = dyn_cast<StoreInst>(I);
      // Any other access is the access stage's to refuse.
      if (L ? !L->isSimple() : !S->isSimple()) continue;
      unsigned Operand = L ? LoadInst::getPointerOperandIndex()
                           : StoreInst::getPointerOperandIndex();
      Value *Pointer = I->getOperand(Operand);
      unsigned Space = Pointer->getType()->getPointerAddressSpace();
      if (PrivateOnly ? Space != 0 :
          Space != StorageAddressSpace && Space != WorkgroupAddressSpace) continue;
      Origin O = origin(Pointer, false);
      PointerChoices Choices(DL, PrivateOnly ? ChoiceRoots::Private : ChoiceRoots::Resource);
      // Validate before the same-root shortcut or a select split. Unknown
      // private roots must not be hidden by scalar PHIs or partial rewrites.
      if (PrivateOnly && !Choices.accepts(Pointer)) continue;
      if (auto *Merge = dyn_cast<PHINode>(O.Root)) {
        Value *Address = sharedRoot(Merge, DL, AC, *I);
        if (!Address && (PrivateOnly || Space == StorageAddressSpace))
          Address = Choices.restore(*Merge);
        if (Address) {
          Merge->replaceAllUsesWith(Address);
          Merge->eraseFromParent();
          // The root may itself be chosen.
          Work.push_back(I);
          Changed = true;
        }
        continue;
      }
      auto *Choice = dyn_cast<SelectInst>(O.Root);
      if (!Choice || !Choice->getCondition()->getType()->isIntegerTy(1)) continue;
      Instruction *Then, *Else;
      SplitBlockAndInsertIfThenElse(heldChoice(*Choice), I->getIterator(),
                                    &Then, &Else);
      // The address of one side: the GEPs of the chosen pointer over that
      // side's base, from the one nearest the root outwards.
      auto Side = [&](Value *Base, Instruction *Before) {
        IRBuilder<> B(Before);
        Value *Address = Base;
        for (GEPOperator *GEP : reverse(O.Geps)) {
          SmallVector<Value *, 4> Indices(GEP->indices());
          Address = B.CreateGEP(GEP->getSourceElementType(), Address, Indices,
                                "", GEP->getNoWrapFlags());
        }
        Instruction *Access = I->clone();
        Access->setOperand(Operand, Address);
        Access->setMetadata(ChosenAccess, MDNode::get(F.getContext(), {}));
        Access->insertBefore(Before->getIterator());
        Work.push_back(Access);
        return Access;
      };
      Instruction *True = Side(Choice->getTrueValue(), Then);
      Instruction *False = Side(Choice->getFalseValue(), Else);
      if (L) {
        PHINode *Chosen = PHINode::Create(L->getType(), 2, "", I->getIterator());
        Chosen->addIncoming(True, Then->getParent());
        Chosen->addIncoming(False, Else->getParent());
        Chosen->takeName(L);
        L->replaceAllUsesWith(Chosen);
      }
      I->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

struct Accesses : PassInfoMixin<Accesses> {
  uint32_t Native;
  explicit Accesses(uint32_t Native) : Native(Native) {}

  // Rust carries a matrix as an opaque i32 token, never as its component bits.
  // Rebuild the entire SSA chain with the KHR type, including loop backedges.
  void matrices(Function &F, ArrayRef<CallInst *> Calls) {
    if (!has(Native, NativeSubgroup))
      fail(*Calls.front(), "BF16 matrices require the native subgroup profile");
    const DataLayout &DL = F.getDataLayout();
    IRBuilder<InstSimplifyFolder> B(F.getContext(), InstSimplifyFolder(DL));
    Type *Matrix = TargetExtType::get(F.getContext(), "spirv.CooperativeMatrixKHR",
                                      {B.getFloatTy()}, {3, 16, 16, 2});
    DenseMap<Instruction *, Instruction *> Typed;
    for (CallInst *Call : Calls) {
      bool Zero = calls(*Call, "__clumsy_spv_bf16_zero");
      bool Store = calls(*Call, "__clumsy_spv_bf16_store");
      if (Call->getType() != (Store ? B.getVoidTy() : B.getInt32Ty()) ||
          Call->arg_size() != (Zero ? 0 : Store ? 2 : 3) ||
          (!Zero && Call->getArgOperand(0)->getType() != B.getInt32Ty()))
        fail(*Call, "invalid BF16 matrix arguments");
      B.SetInsertPoint(Call);
      SmallVector<Value *, 5> Args;
      // Wire up the sum once every possible incoming call has a typed result.
      if (!Zero) Args.push_back(PoisonValue::get(Matrix));
      for (unsigned I = 1; I < Call->arg_size(); ++I) {
        Value *Ptr = Call->getArgOperand(I);
        if (!Ptr->getType()->isPointerTy()) fail(*Call, "invalid BF16 matrix pointer");
        auto A = workgroupAddress(Ptr, B, DL, *Call, true);
        if (!A) fail(*Call, "BF16 matrix access requires a workgroup array");
        checkWorkgroupExtent(*A->Storage, A->Bytes, 16 * 16 * (Store ? 4 : 2), DL, *Call);
        A->Storage->setAlignment(Align(16));
        // Matrix strides and indices count pointee words, not BF16 elements.
        Args.push_back(A->Storage);
        Args.push_back(B.CreateLShr(A->Bytes, B.getInt32(2)));
      }
      SmallVector<Type *, 5> Types;
      for (Value *Arg : Args) Types.push_back(Arg->getType());
      auto Name = (Call->getCalledFunction()->getName() + "_words").str();
      Typed[Call] = B.CreateCall(F.getParent()->getOrInsertFunction(
          Name, FunctionType::get(Store ? B.getVoidTy() : Matrix, Types, false)), Args);
    }
    auto Sum = [&](auto &&Self, Value *V, Instruction &At) -> Value * {
      if (auto *Known = Typed.lookup(dyn_cast<Instruction>(V))) return Known;
      auto *Phi = dyn_cast<PHINode>(V);
      if (!Phi) fail(At, "expected an opaque BF16 matrix accumulator");
      auto *Result = PHINode::Create(Matrix, Phi->getNumIncomingValues(), "", Phi->getIterator());
      Typed[Phi] = Result;
      for (unsigned I = 0; I < Phi->getNumIncomingValues(); ++I)
        Result->addIncoming(Self(Self, Phi->getIncomingValue(I), *Phi), Phi->getIncomingBlock(I));
      return Result;
    };
    for (CallInst *Call : Calls)
      if (!Call->arg_empty())
        Typed.lookup(Call)->setOperand(0, Sum(Sum, Call->getArgOperand(0), *Call));
    for (auto [Old, New] : Typed)
      for (User *U : Old->users())
        if (!Typed.contains(dyn_cast<Instruction>(U)))
          fail(*Old, "BF16 matrix accumulator escapes its opaque operations");
    for (auto [Old, New] : Typed) Old->dropAllReferences();
    for (auto [Old, New] : Typed) Old->eraseFromParent();
  }

  // Keep the object's original byte address and exact store extent. A wide
  // scalar is only a temporary carrier here: ordinary word/halfword/byte
  // accesses go through the same resource lowering as every narrow access.
  // InstCombine removes opaque round trips; WordPairs handles live U64
  // operations built from the resulting words in a portable record.
  static void splitSpan(Instruction &I, Type *Ty, unsigned Bytes,
                        SmallVectorImpl<Instruction *> &Work) {
    auto *L = dyn_cast<LoadInst>(&I);
    auto *S = dyn_cast<StoreInst>(&I);
    Value *Pointer = L ? L->getPointerOperand() : S->getPointerOperand();
    Align Alignment = L ? L->getAlign() : S->getAlign();
    IRBuilder<> B(&I);
    B.SetCurrentDebugLocation(I.getDebugLoc());
    Type *Bits = B.getIntNTy(Bytes * 8);
    Value *ValueBits = L ? ConstantInt::get(Bits, 0)
                        : B.CreateBitCast(S->getValueOperand(), Bits);
    for (unsigned Byte = 0; Byte < Bytes;) {
      unsigned Count = Bytes - Byte >= 4 ? 4 : Bytes - Byte >= 2 ? 2 : 1;
      Type *Piece = B.getIntNTy(Count * 8);
      Value *At = B.CreateConstGEP1_32(B.getInt8Ty(), Pointer, Byte);
      if (L) {
        auto *Load = B.CreateAlignedLoad(Piece, At, commonAlignment(Alignment, Byte));
        if (auto *Chosen = L->getMetadata(ChosenAccess))
          Load->setMetadata(ChosenAccess, Chosen);
        Work.push_back(Load);
        Value *Part = B.CreateZExtOrTrunc(Load, Bits);
        if (Byte) Part = B.CreateShl(Part, Byte * 8);
        ValueBits = B.CreateOr(ValueBits, Part);
      } else {
        Value *Part = Byte ? B.CreateLShr(ValueBits, Byte * 8) : ValueBits;
        auto *Store = B.CreateAlignedStore(B.CreateTrunc(Part, Piece), At,
                                          commonAlignment(Alignment, Byte));
        Work.push_back(Store);
      }
      Byte += Count;
    }
    if (L) L->replaceAllUsesWith(B.CreateBitCast(ValueBits, Ty));
    I.eraseFromParent();
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    const DataLayout &DL = F.getDataLayout();
    auto &DT = AM.getResult<DominatorTreeAnalysis>(F);
    auto &AC = AM.getResult<AssumptionAnalysis>(F);
    DomConditionCache Conditions;
    for (BasicBlock &BB : F)
      if (auto *Branch = dyn_cast<CondBrInst>(BB.getTerminator()))
        Conditions.registerBranch(Branch);
    SmallVector<Instruction *, 16> Work;
    SmallVector<CallInst *, 4> Matrices;
    for (Instruction &I : instructions(F))
      if (isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(I) ||
          atomicForm(I, ""))
        Work.push_back(&I);
      else if (calls(I, "__clumsy_spv_bf16_zero") || calls(I, "__clumsy_spv_bf16_step") ||
               calls(I, "__clumsy_spv_bf16_store"))
        Matrices.push_back(cast<CallInst>(&I));
    bool Changed = !Matrices.empty();
    if (Changed) matrices(F, Matrices);
    for (unsigned Next = 0; Next < Work.size(); ++Next) {
      Instruction *I = Work[Next];
      if (atomicForm(*I, "")) {
        // The marker takes a generic pointer, so its argument is a cast of the
        // resource pointer. The call that replaces it names the resource and
        // the word, the binding's absolute word or the word within a workgroup
        // variable, and keeps that shape through the following InstCombine.
        auto *Call = cast<CallInst>(I);
        if (Call->arg_empty() || !Call->getArgOperand(0)->getType()->isPointerTy())
          fail(*I, "invalid atomic marker signature");
        IRBuilder<InstSimplifyFolder> B(F.getContext(), InstSimplifyFolder(DL));
        B.SetInsertPoint(I);
        Value *Root, *Bytes;
        if (auto A = address(Call->getArgOperand(0), B, DL, *I, true)) {
          if (A->Resource->getArgOperand(0)->getType() != bufferType(F.getContext(), true))
            fail(*I, "atomic access through a read-only storage binding");
          Root = A->Resource;
          Bytes = A->Bytes;
        } else if (auto A = workgroupAddress(Call->getArgOperand(0), B, DL, *I, true)) {
          Root = A->Storage;
          Bytes = A->Bytes;
        } else {
          fail(*I, "atomic pointer must resolve to one resource root after inlining");
        }
        SimplifyQuery Query(DL, &DT, &AC, I);
        Query.DC = &Conditions;
        KnownBits Bits = computeKnownBits(Bytes, Query);
        if (auto *Storage = dyn_cast<GlobalVariable>(Root))
          checkWorkgroupExtent(*Storage, Bytes, 4, DL, *I);
        // Natural alignment is the caller's obligation, as on every target:
        // a packet offset is often aligned only at run time. A displacement
        // known to miss the word is still a certain defect.
        if (Bits.One.getLoBits(2) != 0)
          fail(*I, "atomic byte displacement is not word-aligned");
        SmallVector<Value *, 6> Arguments{
            Root, isa<GlobalVariable>(Root)
                ? B.CreateLShr(Bytes, B.getInt32(2), "clumsy.word")
                : storageWord(B, cast<IntrinsicInst>(Root)->getArgOperand(1), Bytes)};
        append_range(Arguments, drop_begin(Call->args()));
        SmallVector<Type *, 6> Types;
        for (Value *Argument : Arguments) Types.push_back(Argument->getType());
        Value *Lowered = B.CreateCall(F.getParent()->getOrInsertFunction(
            (Call->getCalledFunction()->getName() +
             (isa<GlobalVariable>(Root) ? "_workgroup" : "_storage")).str(),
            FunctionType::get(Call->getType(), Types, false)), Arguments);
        if (!Call->getType()->isVoidTy()) Call->replaceAllUsesWith(Lowered);
        Call->eraseFromParent();
        Changed = true;
        continue;
      }
      auto *L = dyn_cast<LoadInst>(I);
      auto *S = dyn_cast<StoreInst>(I);
      Value *Pointer = L ? L->getPointerOperand()
          : S ? S->getPointerOperand()
          : isa<AtomicRMWInst>(I) ? cast<AtomicRMWInst>(I)->getPointerOperand()
          : cast<AtomicCmpXchgInst>(I)->getPointerOperand();
      unsigned Space = Pointer->getType()->getPointerAddressSpace();
      if (Space != StorageAddressSpace && Space != WorkgroupAddressSpace) continue;
      bool Shared = Space == WorkgroupAddressSpace;
      // An atomic instruction of the donor carries no proven word and no
      // shader scope. Atomics reach a resource through the markers above.
      if ((!L && !S) || (L && !L->isSimple()) || (S && !S->isSimple()))
        fail(*I, Shared
            ? "volatile or native atomic workgroup access is not in this "
              "profile; atomics go through Memory's atomic operations"
            : "volatile or native atomic storage access is not in this "
              "profile; atomics go through Memory's atomic operations");
      Type *Ty = L ? L->getType() : S->getValueOperand()->getType();
      // Address metadata is stored as U64 on the host but often used only
      // after conversion to the donor's U32 usize. Read its low word when
      // every use discards the upper one. Otherwise the ordinary span
      // lowering retains both words. Volatile/atomic reads never take this path.
      bool LowWord = L && Ty->isIntegerTy(64) && !L->use_empty() &&
          all_of(L->users(), [](User *U) {
            auto *Trunc = dyn_cast<TruncInst>(U);
            return Trunc && Trunc->getType()->isIntegerTy(32);
          });
      if (LowWord) Ty = Type::getInt32Ty(F.getContext());
      auto *Integer = dyn_cast<IntegerType>(Ty);
      unsigned Width = Integer ? Integer->getBitWidth() : 0;
      if ((!LowWord && Width >= 24 && Width <= 128 && Width != 32 && Width % 8 == 0) ||
          (Ty->isDoubleTy() && has(Native, NativeFloat64))) {
        splitSpan(*I, Ty, DL.getTypeStoreSize(Ty).getFixedValue(), Work);
        Changed = true;
        continue;
      }
      // A resource holds a `half` as sixteen bits in every record; only a
      // record lowered for the type reads those bits as one.
      if (!(Ty->isIntegerTy(8) || Ty->isIntegerTy(16) ||
            Ty->isIntegerTy(32) || Ty->isFloatTy() ||
            (Ty->isHalfTy() && has(Native, NativeFloat16))))
        fail(*I, Shared
            ? "workgroup values must lower to byte-width integer scalars up to "
              "16 bytes, F32 or native F16/F64"
            : "storage values must lower to byte-width integer scalars up to "
              "16 bytes, F32 or native F16/F64");
      unsigned Bytes = DL.getTypeStoreSize(Ty).getFixedValue();
      IRBuilder<InstSimplifyFolder> B(F.getContext(), InstSimplifyFolder(DL));
      B.SetInsertPoint(I);
      auto ReplaceLoad = [&](Value *Loaded) {
        if (!LowWord) {
          L->replaceAllUsesWith(Loaded);
          return;
        }
        while (!L->use_empty()) {
          auto *Trunc = cast<TruncInst>(*L->user_begin());
          Trunc->replaceAllUsesWith(Loaded);
          Trunc->eraseFromParent();
        }
      };
      if (Shared) {
        auto A = workgroupAddress(Pointer, B, DL, *I, false);
        if (!A)
          fail(*I, "workgroup pointer must resolve to one shared-memory "
                   "declaration after inlining");
        SimplifyQuery Query(DL, &DT, &AC, I);
        Query.DC = &Conditions;
        KnownBits Bits = computeKnownBits(A->Bytes, Query);
        checkWorkgroupExtent(*A->Storage, A->Bytes, Bytes, DL, *I);
        // A direct word access would not survive the InstCombine that follows:
        // it folds the index into a byte GEP and the bit cast into a float
        // access, and the encoder has no form for either. Calls stay intact.
        bool WholeWord = Bytes == 4 && Bits.countMinTrailingZeros() >= 2;
        Module *M = F.getParent();
        Type *I32 = B.getInt32Ty();
        Type *Words = A->Storage->getType();
        Value *At = WholeWord
            ? B.CreateLShr(A->Bytes, B.getInt32(2), "clumsy.word", true)
            : A->Bytes;
        if (L) {
          Value *Loaded = WholeWord
              ? B.CreateCall(M->getOrInsertFunction(
                    "__clumsy_spv_workgroup_load_word", I32, Words, I32),
                    {A->Storage, At})
              : B.CreateCall(M->getOrInsertFunction(
                    "__clumsy_spv_workgroup_load_bits", I32, Words, I32, I32),
                    {A->Storage, At, B.getInt32(Bytes)});
          ReplaceLoad(fromWord(B, Loaded, Ty));
        } else {
          Value *Stored = toWord(B, S->getValueOperand());
          if (WholeWord)
            B.CreateCall(M->getOrInsertFunction(
                "__clumsy_spv_workgroup_store_word", B.getVoidTy(), Words, I32, I32),
                {A->Storage, At, Stored});
          else
            B.CreateCall(M->getOrInsertFunction(
                "__clumsy_spv_workgroup_store_bits", B.getVoidTy(), Words, I32, I32, I32),
                {A->Storage, At, Stored, B.getInt32(Bytes)});
        }
        I->eraseFromParent();
        Changed = true;
        continue;
      }
      auto A = address(Pointer, B, DL, *I, false);
      if (!A)
        fail(*I, "storage pointer must resolve to one resource root after inlining");
      SimplifyQuery Query(DL, &DT, &AC, I);
      Query.DC = &Conditions;
      KnownBits Bits = computeKnownBits(A->Bytes, Query);
      bool WholeWord = Bytes == 4 && Bits.countMinTrailingZeros() >= 2;
      Value *Handle = A->Resource->getArgOperand(0);
      bool Writable = Handle->getType() == bufferType(F.getContext(), true);
      if (S && !Writable)
        fail(*I, "store through a read-only storage binding");
      Value *BaseWord = A->Resource->getArgOperand(1);
      // The InstCombine that follows merges a load in each arm of a branch
      // into one load through a phi of the two addresses, a pointer between
      // two bindings again. A call stays in its arm.
      bool Kept = L && L->hasMetadata(ChosenAccess);
      Value *Index = WholeWord ? storageWord(B, BaseWord, A->Bytes) : nullptr;
      Value *WordPointer = nullptr;
      if (WholeWord && !Kept)
        WordPointer = B.CreateCall(A->Resource->getCalledFunction(),
                                  {Handle, Index}, "clumsy.address");
      if (L) {
        Value *Value;
        if (WholeWord && Kept) {
          FunctionCallee Leaf = F.getParent()->getOrInsertFunction(
              Writable ? "__clumsy_spv_load_word" : "__clumsy_spv_load_word_readonly",
              B.getInt32Ty(), Handle->getType(), B.getInt32Ty());
          Value = B.CreateCall(Leaf, {Handle, Index});
        } else if (WholeWord) {
          auto *Load = B.CreateLoad(B.getInt32Ty(), WordPointer);
          Load->setAlignment(Align(4));
          Value = Load;
        } else {
          FunctionCallee Leaf = F.getParent()->getOrInsertFunction(
              Writable ? "__clumsy_spv_load_bits" : "__clumsy_spv_load_bits_readonly",
              B.getInt32Ty(), Handle->getType(),
              B.getInt32Ty(), B.getInt32Ty(), B.getInt32Ty());
          Value = B.CreateCall(Leaf, {Handle, BaseWord, A->Bytes, B.getInt32(Bytes)});
        }
        ReplaceLoad(fromWord(B, Value, Ty));
      } else {
        Value *Bits = toWord(B, S->getValueOperand());
        if (WholeWord) {
          auto *Store = B.CreateStore(Bits, WordPointer);
          Store->setAlignment(Align(4));
        } else {
          FunctionCallee Leaf = F.getParent()->getOrInsertFunction(
              "__clumsy_spv_store_bits", B.getVoidTy(), Handle->getType(),
              B.getInt32Ty(), B.getInt32Ty(), B.getInt32Ty(), B.getInt32Ty());
          B.CreateCall(Leaf, {Handle, BaseWord, A->Bytes, Bits, B.getInt32(Bytes)});
        }
      }
      // Widened word accesses must not inherit range/TBAA/noalias metadata that
      // described only the original narrow logical object.
      I->eraseFromParent();
      Changed = true;
    }
    // Every address an index bound guards is resolved now, so the bound
    // becomes the minimum it stands for.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *Call = dyn_cast<CallInst>(&I);
      Function *Callee = Call ? Call->getCalledFunction() : nullptr;
      if (!Callee || Callee->getName() != IndexBound) continue;
      // The optimizer may merge two bounds into one call whose count is no
      // longer a constant; nothing then states which bound the access met.
      auto *Count = dyn_cast<ConstantInt>(Call->getArgOperand(1));
      if (!Count || Count->isZero())
        fail(*Call, "an index bound must keep its nonzero constant until its "
                    "access is resolved");
      IRBuilder<> B(Call);
      APInt Last = Count->getValue() - 1;
      Value *Held = B.CreateBinaryIntrinsic(Intrinsic::umin,
                                            Call->getArgOperand(0), B.getInt(Last));
      Held->takeName(Call);
      Call->replaceAllUsesWith(Held);
      Call->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

bool containsPointer(Type *Ty) {
  if (Ty->isPointerTy()) return true;
  for (Type *Element : Ty->subtypes())
    if (containsPointer(Element)) return true;
  return false;
}

// Expose small initialized byte copies and fixed fills before SROA and
// resource selection. Private spans must fit a pointer-free allocation;
// resource spans keep the caller's bounds contract. Fills use a counted loop
// so adjacent stores coalesced by LLVM do not require unbounded IR expansion.
struct PacketCopies : PassInfoMixin<PacketCopies> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    auto Fits = [&](Value *Pointer, uint64_t Bytes) {
      unsigned Space = Pointer->getType()->getPointerAddressSpace();
      if (Space == StorageAddressSpace || Space == WorkgroupAddressSpace) return true;
      if (Space != 0) return false;
      int64_t Offset = 0;
      auto *A = dyn_cast<AllocaInst>(GetPointerBaseWithConstantOffset(Pointer, Offset, DL));
      if (!A || !A->isStaticAlloca() || A->isArrayAllocation() ||
          A->getAddressSpace() != 0 || Offset < 0 ||
          containsPointer(A->getAllocatedType()))
        return false;
      TypeSize Size = DL.getTypeAllocSize(A->getAllocatedType());
      return !Size.isScalable() && Bytes <= Size.getFixedValue() &&
             uint64_t(Offset) <= Size.getFixedValue() - Bytes;
    };
    bool Changed = false;
    SmallVector<MemSetInst *, 4> Fills;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (auto *Fill = dyn_cast<MemSetInst>(&I); Fill && !Fill->isVolatile()) {
        auto *Length = dyn_cast<ConstantInt>(Fill->getLength());
        if (Length && Length->getValue().getActiveBits() <= 32 &&
            Fits(Fill->getDest(), Length->getZExtValue()))
          Fills.push_back(Fill);
        continue;
      }
      auto *Copy = dyn_cast<MemTransferInst>(&I);
      if (!Copy || Copy->isVolatile()) continue;
      auto *Length = dyn_cast<ConstantInt>(Copy->getLength());
      if (!Length || Length->isZero() || Length->getValue().ugt(256)) continue;
      uint64_t Bytes = Length->getZExtValue();
      // A software matrix fragment can copy up to 64 words. Keep larger
      // transfers limited to whole aligned words, not arbitrary byte moves.
      if (Bytes > 16 && (Bytes % 4 || Copy->getSourceAlign().valueOrOne() < Align(4) ||
                         Copy->getDestAlign().valueOrOne() < Align(4))) continue;
      if (!Fits(Copy->getSource(), Bytes) || !Fits(Copy->getDest(), Bytes)) continue;
      // Disjoint private slices let SROA promote overlapping moves. Resource
      // accesses retain their packed-word decomposition even when unaligned.
      unsigned Piece = 4;
      if (Copy->getSourceAddressSpace() == 0)
        Piece = std::min<uint64_t>(Piece, Copy->getSourceAlign().valueOrOne().value());
      if (Copy->getDestAddressSpace() == 0)
        Piece = std::min<uint64_t>(Piece, Copy->getDestAlign().valueOrOne().value());
      IRBuilder<> B(Copy);
      B.SetCurrentDebugLocation(Copy->getDebugLoc());
      SmallVector<std::pair<unsigned, Value *>, 5> Pieces;
      for (unsigned Byte = 0; Byte < Bytes;) {
        unsigned Count = Piece >= 4 && Bytes - Byte >= 4 ? 4 :
                         Piece >= 2 && Bytes - Byte >= 2 ? 2 : 1;
        Value *Source = B.CreateConstGEP1_32(B.getInt8Ty(), Copy->getSource(), Byte);
        Pieces.push_back({Byte, B.CreateAlignedLoad(
            B.getIntNTy(Count * 8), Source,
            commonAlignment(Copy->getSourceAlign().valueOrOne(), Byte))});
        Byte += Count;
      }
      // Read the entire source first: memmove permits overlap in either direction.
      for (auto [Byte, Value] : Pieces) {
        auto *Destination = B.CreateConstGEP1_32(B.getInt8Ty(), Copy->getDest(), Byte);
        B.CreateAlignedStore(Value, Destination,
                            commonAlignment(Copy->getDestAlign().valueOrOne(), Byte));
      }
      Copy->eraseFromParent();
      Changed = true;
    }
    // Expand only after collecting the calls: LLVM splits their blocks. The
    // original constant length fits the pointer-32 layout; an I32 loop also
    // avoids introducing wide address arithmetic for an I64 intrinsic suffix.
    for (MemSetInst *Fill : Fills) {
      IRBuilder<> B(Fill);
      B.SetCurrentDebugLocation(Fill->getDebugLoc());
      Value *Length = B.getInt32(cast<ConstantInt>(Fill->getLength())->getZExtValue());
      auto *Narrow = cast<MemSetInst>(B.CreateMemSet(
          Fill->getRawDest(), Fill->getValue(), Length, Fill->getDestAlign()));
      expandMemSetAsLoop(Narrow);
      Narrow->eraseFromParent();
      Fill->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// The one workgroup form the encoder is given: an access chain into a
// declaration's U32 array.
bool isWorkgroupWord(const Value *Pointer) {
  auto *G = dyn_cast<GetElementPtrInst>(Pointer);
  if (!G || G->getNumIndices() != 2) return false;
  auto *Storage = dyn_cast<GlobalVariable>(G->getPointerOperand());
  auto *First = dyn_cast<ConstantInt>(G->getOperand(1));
  return Storage && isWorkgroupStorage(*Storage) &&
         G->getSourceElementType() == Storage->getValueType() && First &&
         First->isZero();
}

// Logical SPIR-V addresses an array by its element type, not a byte offset.
// Workgroup leaves use plain U32 pointers, and InstCombine folds private-word
// array accesses back to byte GEPs. Restore typed chains after the last
// InstCombine: LLVM 23 otherwise crashes on dynamic byte offsets or introduces
// Int64 constants for constant private indices. Bounds remain the caller's
// contract; this only changes an exactly word-scaled address representation.
struct WordArrays : PassInfoMixin<WordArrays> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      unsigned Operand;
      if (isa<LoadInst>(I)) Operand = LoadInst::getPointerOperandIndex();
      else if (isa<StoreInst>(I)) Operand = StoreInst::getPointerOperandIndex();
      else if (isa<AtomicRMWInst>(I)) Operand = AtomicRMWInst::getPointerOperandIndex();
      else if (sharedMatrixAccess(I)) Operand = 0;
      else continue;
      Value *Pointer = I.getOperand(Operand);
      unsigned Space = Pointer->getType()->getPointerAddressSpace();
      if (Space != 0 && Space != WorkgroupAddressSpace) continue;
      Origin O = origin(Pointer, false);
      Type *StorageType;
      if (Space == WorkgroupAddressSpace) {
        if (isWorkgroupWord(Pointer)) continue;
        auto *Storage = dyn_cast<GlobalVariable>(O.Root);
        if (!Storage || !isWorkgroupStorage(*Storage))
          fail(I, "workgroup pointer must resolve to one shared-memory "
                  "declaration after inlining");
        StorageType = Storage->getValueType();
      } else {
        auto *Storage = dyn_cast<AllocaInst>(O.Root);
        auto *Array = Storage ? dyn_cast<ArrayType>(Storage->getAllocatedType()) : nullptr;
        if (!Array || !Array->getElementType()->isIntegerTy(32)) continue;
        Type *ValueType = nullptr;
        if (auto *Load = dyn_cast<LoadInst>(&I); Load && Load->isSimple())
          ValueType = Load->getType();
        if (auto *Store = dyn_cast<StoreInst>(&I); Store && Store->isSimple())
          ValueType = Store->getValueOperand()->getType();
        if (!ValueType || (!ValueType->isIntegerTy(32) && !ValueType->isFloatTy())) continue;
        StorageType = Array;
      }
      IRBuilder<InstSimplifyFolder> B(F.getContext(), InstSimplifyFolder(DL));
      B.SetInsertPoint(&I);
      Value *Word = B.getInt32(0);
      for (GEPOperator *GEP : O.Geps) {
        SmallMapVector<Value *, APInt, 4> Variables;
        APInt Constant(32, 0);
        if (!GEP->collectOffset(DL, 32, Variables, Constant))
          fail(I, "scalable GEP offsets are not supported");
        auto Unscaled = [&]() {
          if (Space == WorkgroupAddressSpace)
            fail(I, "workgroup address is not word-scaled; workgroup accesses "
                    "must come through the Compute leaves");
          fail(I, "private word-array address is not word-scaled");
        };
        if (Constant.urem(4)) Unscaled();
        Word = B.CreateAdd(Word, ConstantInt::get(B.getInt32Ty(), Constant.ashr(2)));
        for (auto &[Variable, Scale] : Variables) {
          Value *Index = B.CreateSExtOrTrunc(Variable, B.getInt32Ty());
          // InstCombine can put a private fragment's stride in the byte
          // index rather than the GEP type. Prove divisibility before shifting.
          if (Scale.urem(4)) {
            if (Space == WorkgroupAddressSpace ||
                Scale.countr_zero() + computeKnownBits(Index, DL).countMinTrailingZeros() < 2)
              Unscaled();
            Index = B.CreateAShr(B.CreateMul(Index, ConstantInt::get(B.getInt32Ty(), Scale)), 2);
          } else {
            Index = B.CreateMul(Index, ConstantInt::get(B.getInt32Ty(), Scale.ashr(2)));
          }
          Word = B.CreateAdd(Word, Index);
        }
      }
      // Built without folding: a constant index must stay an access chain
      // rather than become a constant expression or the bare variable.
      Value *Typed = GetElementPtrInst::Create(
          StorageType, O.Root, {B.getInt32(0), Word},
          Space == WorkgroupAddressSpace ? "clumsy.shared" : "clumsy.private",
          I.getIterator());
      // InstCombine can also fold an F32 bitcast into a load/store through a
      // word-array pointer. Keep the pointee U32 and transport its bits outside
      // memory, just as for storage-buffer words.
      if (auto *Load = dyn_cast<LoadInst>(&I);
          Load && Load->isSimple() && Load->getType()->isFloatTy()) {
        Value *Bits = B.CreateAlignedLoad(B.getInt32Ty(), Typed, Load->getAlign());
        Load->replaceAllUsesWith(B.CreateBitCast(Bits, Load->getType()));
        Load->eraseFromParent();
      } else if (auto *Store = dyn_cast<StoreInst>(&I);
                 Store && Store->isSimple() && Store->getValueOperand()->getType()->isFloatTy()) {
        B.CreateAlignedStore(B.CreateBitCast(Store->getValueOperand(), B.getInt32Ty()),
                             Typed, Store->getAlign());
        Store->eraseFromParent();
      } else I.setOperand(Operand, Typed);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// The access stage loads and stores a whole storage word as U32 and casts an
// F32 value at the boundary. The InstCombine that follows folds that cast into
// an F32 load or store of the word, and LLVM 23's SPIR-V encoder crashes while
// legalizing that pointer cast. After the last InstCombine, this stage moves
// the cast back outside the access.
struct StorageWords : PassInfoMixin<StorageWords> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (auto *L = dyn_cast<LoadInst>(&I);
          L && L->isSimple() && L->getType()->isFloatTy() &&
          L->getPointerAddressSpace() == StorageAddressSpace) {
        IRBuilder<> B(L);
        Value *Word = B.CreateAlignedLoad(B.getInt32Ty(), L->getPointerOperand(),
                                          L->getAlign());
        L->replaceAllUsesWith(B.CreateBitCast(Word, L->getType()));
        L->eraseFromParent();
        Changed = true;
      } else if (auto *S = dyn_cast<StoreInst>(&I);
                 S && S->isSimple() && S->getValueOperand()->getType()->isFloatTy() &&
                 S->getPointerAddressSpace() == StorageAddressSpace) {
        IRBuilder<> B(S);
        B.CreateAlignedStore(B.CreateBitCast(S->getValueOperand(), B.getInt32Ty()),
                             S->getPointerOperand(), S->getAlign());
        S->eraseFromParent();
        Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// LLVM's shader encoder declares every integer unsigned, and Naga takes an
// integer operation's signedness from its types rather than its opcode, except
// for comparisons. These operations would therefore compute their U32 meaning.
bool isSignedOperation(const Instruction &I) {
  switch (I.getOpcode()) {
  case Instruction::AShr:
  case Instruction::SDiv:
  case Instruction::SRem:
  case Instruction::SIToFP:
  case Instruction::FPToSI:
    return true;
  default:
    break;
  }
  if (auto *II = dyn_cast<IntrinsicInst>(&I))
    switch (II->getIntrinsicID()) {
    case Intrinsic::smin:
    case Intrinsic::smax:
    case Intrinsic::abs:
    case Intrinsic::fptosi_sat:
      return true;
    default:
      break;
    }
  return false;
}

// The same result from logical shifts, unsigned division and conversion,
// selects and signed comparisons, which Naga keeps signed. Signed remainder
// also needs this form at 64 bits: baseline Vulkan does not define OpSRem for
// negative operands without maintenance8. With m all ones for a negative x
// and zero otherwise, (x ^ m) - m is the unsigned magnitude, including the
// signed minimum, and the same expression applies or removes a sign.
Value *unsignedForm(Instruction &I) {
  if (!isSignedOperation(I)) return nullptr;
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  Value *X = I.getOperand(0);
  Type *Int = isa<SIToFPInst>(I) ? X->getType() : I.getType();
  unsigned Bits = Int->getScalarSizeInBits();
  if (!Int->getScalarType()->isIntegerTy(32) &&
      !(I.getOpcode() == Instruction::SRem && Int->getScalarType()->isIntegerTy(64)))
    return nullptr;
  IRBuilder<> B(&I);
  auto Word = [&](uint64_t Value) { return ConstantInt::get(Int, Value); };
  auto Sign = [&](Value *V) { return B.CreateSub(Word(0), B.CreateLShr(V, Word(Bits - 1))); };
  auto Apply = [&](Value *V, Value *Mask) {
    return B.CreateSub(B.CreateXor(V, Mask), Mask);
  };
  switch (Call ? Call->getIntrinsicID() : Intrinsic::not_intrinsic) {
  case Intrinsic::smin:
    return B.CreateSelect(B.CreateICmpSLT(X, I.getOperand(1)), X, I.getOperand(1));
  case Intrinsic::smax:
    return B.CreateSelect(B.CreateICmpSGT(X, I.getOperand(1)), X, I.getOperand(1));
  case Intrinsic::abs:
    return Apply(X, Sign(X));
  case Intrinsic::fptosi_sat: {
    // Decided on the F32 bits: SPIR-V's NaN test OpUnordered is Kernel-only,
    // Naga writes the unordered comparisons as ordered WGSL operators, and
    // integer comparisons place infinities and NaNs exactly. Leave other
    // sources to Verify.
    if (!X->getType()->getScalarType()->isFloatTy()) return nullptr;
    Value *Bits = B.CreateBitCast(X, Int);
    Value *AbsBits = B.CreateAnd(Bits, Word(0x7fffffff));
    // 0x4f000000 is 2^31; larger magnitudes, infinities and NaNs take it.
    Value *Capped = B.CreateSelect(B.CreateICmpUGE(AbsBits, Word(0x4f000000)),
                                   Word(0x4f000000), AbsBits);
    Value *Magnitude = B.CreateFPToUI(B.CreateBitCast(Capped, X->getType()), Int);
    Value *Positive = B.CreateSelect(B.CreateICmpUGT(Magnitude, Word(0x7fffffff)),
                                     Word(0x7fffffff), Magnitude);
    Value *Saturated =
        B.CreateSelect(B.CreateICmpSLT(Bits, Word(0)), B.CreateNeg(Magnitude), Positive);
    return B.CreateSelect(B.CreateICmpUGT(AbsBits, Word(0x7f800000)), Word(0), Saturated);
  }
  default:
    break;
  }
  switch (I.getOpcode()) {
  case Instruction::AShr: {
    // x >> s is m ^ ((x ^ m) >>> s) for every amount the shift defines.
    Value *M = Sign(X);
    return B.CreateXor(M, B.CreateLShr(B.CreateXor(X, M), I.getOperand(1)));
  }
  case Instruction::SDiv:
  case Instruction::SRem: {
    Value *Y = I.getOperand(1);
    Value *MX = Sign(X), *MY = Sign(Y);
    // The quotient is negative when the signs differ; the remainder takes
    // the dividend's sign.
    if (I.getOpcode() == Instruction::SDiv)
      return Apply(B.CreateUDiv(Apply(X, MX), Apply(Y, MY)), B.CreateXor(MX, MY));
    return Apply(B.CreateURem(Apply(X, MX), Apply(Y, MY)), MX);
  }
  case Instruction::SIToFP: {
    // Round-to-nearest is symmetric, so negating the rounded magnitude
    // rounds the signed value.
    Value *Magnitude = B.CreateUIToFP(Apply(X, Sign(X)), I.getType());
    return B.CreateSelect(B.CreateICmpSLT(X, Word(0)), B.CreateFNeg(Magnitude), Magnitude);
  }
  case Instruction::FPToSI: {
    // Truncating the magnitude is exact wherever the signed result exists.
    Value *Magnitude = B.CreateFPToUI(B.CreateUnaryIntrinsic(Intrinsic::fabs, X), Int);
    return B.CreateSelect(B.CreateFCmpOLT(X, ConstantFP::get(X->getType(), 0.0)),
                          B.CreateNeg(Magnitude), Magnitude);
  }
  default:
    return nullptr;
  }
}

bool isUnsignedSaturation(const Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  return Call && Call->getIntrinsicID() == Intrinsic::fptoui_sat;
}

// LLVM's shader encoder marks a saturating conversion SaturatedConversion, a
// decoration only OpenCL environments accept, so the unsigned one is written
// out like the signed one and decided on the same F32 bits: a value below
// 2^32 with a clear sign bit converts, 2^32 up to infinity takes the maximum,
// and a set sign bit or a NaN takes zero. The operand of the conversion is in
// range on every path. Null when I is not that conversion from F32 to U32.
Value *saturatedUnsignedForm(Instruction &I) {
  if (!isUnsignedSaturation(I)) return nullptr;
  Value *X = I.getOperand(0);
  Type *Int = I.getType();
  if (!Int->getScalarType()->isIntegerTy(32) || !X->getType()->getScalarType()->isFloatTy())
    return nullptr;
  IRBuilder<> B(&I);
  auto Word = [&](uint64_t Value) { return ConstantInt::get(Int, Value); };
  Value *Bits = B.CreateBitCast(X, Int);
  // 0x4f800000 is 2^32 and 0x7f800000 is infinity.
  Value *Converts = B.CreateICmpULT(Bits, Word(0x4f800000));
  Value *Converted = B.CreateFPToUI(
      B.CreateBitCast(B.CreateSelect(Converts, Bits, Word(0)), X->getType()), Int);
  Value *Outside =
      B.CreateSelect(B.CreateICmpULE(Bits, Word(0x7f800000)), Word(0xffffffff), Word(0));
  return B.CreateSelect(Converts, Converted, Outside);
}

// F64 has exact U32 bounds, so native comparisons can clamp its conversion
// without Int64 bit classification. Every FPToUI operand stays in range,
// including the unselected side of a select and either sign of NaN.
Value *saturatedDoubleWordForm(Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  if (!Call || !I.getType()->getScalarType()->isIntegerTy(32)) return nullptr;
  bool Signed = Call->getIntrinsicID() == Intrinsic::fptosi_sat;
  if (!Signed && Call->getIntrinsicID() != Intrinsic::fptoui_sat) return nullptr;
  Value *X = Call->getArgOperand(0);
  if (!X->getType()->getScalarType()->isDoubleTy()) return nullptr;
  IRBuilder<> B(&I);
  X = B.CreateFreeze(X);
  Type *Int = I.getType();
  auto Word = [&](uint64_t V) { return ConstantInt::get(Int, V); };
  auto Float = [&](double V) { return ConstantFP::get(X->getType(), V); };
  Value *Zero = Float(0.0);
  if (!Signed) {
    Value *Inside = B.CreateAnd(B.CreateFCmpOGE(X, Zero), B.CreateFCmpOLT(X, Float(4294967296.0)));
    Value *Converted = B.CreateFPToUI(B.CreateSelect(Inside, X, Zero), Int);
    Value *Outside = B.CreateSelect(B.CreateFCmpOGE(X, Float(4294967296.0)), Word(0xffffffff), Word(0));
    return B.CreateSelect(Inside, Converted, Outside);
  }
  Value *Magnitude = B.CreateUnaryIntrinsic(Intrinsic::fabs, X);
  Value *Limit = Float(2147483648.0);
  Value *Capped = B.CreateSelect(B.CreateFCmpOLT(Magnitude, Limit), Magnitude, Limit);
  Value *Converted = B.CreateFPToUI(Capped, Int);
  Value *Positive = B.CreateSelect(B.CreateICmpUGT(Converted, Word(0x7fffffff)), Word(0x7fffffff), Converted);
  Value *Result = B.CreateSelect(B.CreateFCmpOLT(X, Zero), B.CreateNeg(Converted), Positive);
  return B.CreateSelect(B.CreateFCmpORD(X, X), Result, Word(0));
}

Value *saturatedUnsignedArithmetic(Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  if (!Call || (Call->getIntrinsicID() != Intrinsic::usub_sat &&
                Call->getIntrinsicID() != Intrinsic::uadd_sat) ||
      !I.getType()->isIntegerTy(32)) return nullptr;
  IRBuilder<> B(&I);
  // Each intrinsic operand is used once. The comparison and arithmetic must use
  // the same choice, including when an input is undef or poison.
  Value *X = B.CreateFreeze(Call->getArgOperand(0));
  Value *Y = B.CreateFreeze(Call->getArgOperand(1));
  if (Call->getIntrinsicID() == Intrinsic::uadd_sat) {
    Value *Sum = B.CreateAdd(X, Y);
    return B.CreateSelect(B.CreateICmpULT(Sum, X), B.getInt32(UINT32_MAX), Sum);
  }
  return B.CreateSelect(B.CreateICmpULT(X, Y), B.getInt32(0), B.CreateSub(X, Y));
}

// After the last InstCombine, which would fold these expansions back into the
// signed operations, this stage rewrites each signed operation on 32-bit
// integers in its unsigned form, along with I64 remainder and the unsigned
// saturating conversion and scalar I32 saturating addition/subtraction.
// LLVM 23 cannot select the latter intrinsics for Vulkan.
// Keeping the I32 forms common preserves existing WGSL
// translations; it does not make Naga's opcode limits native verifier rules.
struct SignedOps : PassInfoMixin<SignedOps> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Unsigned = saturatedDoubleWordForm(I);
      if (!Unsigned) Unsigned = unsignedForm(I);
      if (!Unsigned) Unsigned = saturatedUnsignedForm(I);
      if (!Unsigned) Unsigned = saturatedUnsignedArithmetic(I);
      if (!Unsigned) continue;
      Unsigned->takeName(&I);
      I.replaceAllUsesWith(Unsigned);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Scalar I64 conversions use the same word graph as ordinary integer code.
// Form the IEEE bits directly: an F64 intermediate can double-round I64 to
// F32, and shader float controls need not provide RTE32. F64 remains a native
// floating capability, even when bit legalization later erases its live type.
struct NumericConversions : PassInfoMixin<NumericConversions> {
  uint32_t Native;
  explicit NumericConversions(uint32_t Native) : Native(Native) {}

  Value *toFloat(Instruction &I) {
    bool Signed = I.getOpcode() == Instruction::SIToFP;
    if (!Signed && I.getOpcode() != Instruction::UIToFP) return nullptr;
    Type *Float = I.getType();
    bool Double = Float->isDoubleTy();
    if ((!Double && !Float->isFloatTy()) || !I.getOperand(0)->getType()->isIntegerTy(64))
      return nullptr;
    if (Double && (!has(Native, NativeFloat64) || has(Native, NativeInt64))) return nullptr;
    IRBuilder<> B(&I);
    Value *X = B.CreateFreeze(I.getOperand(0));
    Value *Negative = Signed ? B.CreateICmpSLT(X, B.getInt64(0)) : B.getFalse();
    Value *Magnitude = B.CreateSelect(Negative, B.CreateNeg(X), X);
    unsigned Fraction = Double ? 52 : 23, Bias = Double ? 1023 : 127;
    Value *Zero = B.CreateICmpEQ(Magnitude, B.getInt64(0));
    Value *Leading = B.CreateIntrinsic(Intrinsic::ctlz, {B.getInt64Ty()}, {Magnitude, B.getFalse()});
    Value *Top = B.CreateSelect(Zero, B.getInt32(0),
        B.CreateSub(B.getInt32(63), B.CreateTrunc(Leading, B.getInt32Ty())));
    Value *Right = B.CreateICmpUGT(Top, B.getInt32(Fraction));
    Value *RS = B.CreateSelect(Right, B.CreateSub(Top, B.getInt32(Fraction)), B.getInt32(0));
    Value *LS = B.CreateSelect(Right, B.getInt32(0), B.CreateSub(B.getInt32(Fraction), Top));
    auto Wide = [&](Value *V) { return B.CreateZExt(V, B.getInt64Ty()); };
    Value *Significand = B.CreateSelect(Right,
        B.CreateLShr(Magnitude, Wide(RS)), B.CreateShl(Magnitude, Wide(LS)));
    Value *Mask = B.CreateSub(B.CreateShl(B.getInt64(1), Wide(RS)), B.getInt64(1));
    Value *Remainder = B.CreateAnd(Magnitude, Mask);
    // Every shift must be defined even in a discarded select/and operand.
    Value *HalfShift = B.CreateSelect(Right, B.CreateSub(RS, B.getInt32(1)), B.getInt32(0));
    Value *Half = B.CreateShl(B.getInt64(1), Wide(HalfShift));
    Value *Odd = B.CreateICmpNE(B.CreateAnd(Significand, B.getInt64(1)), B.getInt64(0));
    Value *Round = B.CreateAnd(Right, B.CreateOr(B.CreateICmpUGT(Remainder, Half),
        B.CreateAnd(B.CreateICmpEQ(Remainder, Half), Odd)));
    Value *Rounded = B.CreateAdd(Significand, B.CreateZExt(Round, B.getInt64Ty()));
    // Adding the implicit leading bit also carries a rounded significand
    // overflow into the exponent, including U64::MAX rounding up to 2^64.
    Value *Exponent = B.CreateShl(Wide(B.CreateAdd(Top, B.getInt32(Bias - 1))), Fraction);
    Value *Bits = B.CreateAdd(Exponent, Rounded);
    Bits = B.CreateOr(Bits, B.CreateSelect(Negative,
        B.getInt64(uint64_t(1) << (Double ? 63 : 31)), B.getInt64(0)));
    Bits = B.CreateSelect(Zero, B.getInt64(0), Bits);
    if (!Double) Bits = B.CreateTrunc(Bits, B.getInt32Ty());
    Value *Result = B.CreateBitCast(Bits, Float);
    if (!Signed && I.hasNonNeg())
      Result = B.CreateSelect(B.CreateICmpSLT(X, B.getInt64(0)), PoisonValue::get(Float), Result);
    return Result;
  }

  Value *fromFloat(Instruction &I) {
    bool Signed = I.getOpcode() == Instruction::FPToSI;
    bool Raw = Signed || I.getOpcode() == Instruction::FPToUI;
    bool Saturated = false;
    if (auto *Call = dyn_cast<IntrinsicInst>(&I)) {
      Signed = Call->getIntrinsicID() == Intrinsic::fptosi_sat;
      Saturated = Signed || Call->getIntrinsicID() == Intrinsic::fptoui_sat;
    }
    if ((!Raw && !Saturated) || !I.getType()->isIntegerTy(64)) return nullptr;
    Value *X = I.getOperand(0);
    bool Double = X->getType()->isDoubleTy();
    if ((!Double && !X->getType()->isFloatTy()) || (Double && !has(Native, NativeFloat64)))
      return nullptr;
    if (Raw && has(Native, NativeInt64)) return nullptr;
    IRBuilder<> B(&I);
    Type *BitsTy = Double ? B.getInt64Ty() : B.getInt32Ty();
    auto BitsConstant = [&](uint64_t V) { return ConstantInt::get(BitsTy, V); };
    unsigned Fraction = Double ? 52 : 23, Bias = Double ? 1023 : 127;
    uint64_t SignBit = uint64_t(1) << (Double ? 63 : 31);
    Value *Bits = B.CreateFreeze(B.CreateBitCast(X, BitsTy));
    Value *Negative = B.CreateICmpNE(B.CreateAnd(Bits, BitsConstant(SignBit)), BitsConstant(0));
    Value *MagnitudeBits = B.CreateAnd(Bits, BitsConstant(SignBit - 1));
    Value *Exponent = B.CreateLShr(MagnitudeBits, Fraction);
    Value *InRange = B.CreateAnd(B.CreateICmpUGE(Exponent, BitsConstant(Bias)),
                                B.CreateICmpULT(Exponent, BitsConstant(Bias + 64)));
    Value *Power = B.CreateSelect(InRange, B.CreateSub(Exponent, BitsConstant(Bias)), BitsConstant(0));
    if (!Double) Power = B.CreateZExt(Power, B.getInt64Ty());
    Value *Significand = B.CreateOr(
        B.CreateAnd(MagnitudeBits, BitsConstant((uint64_t(1) << Fraction) - 1)),
        BitsConstant(uint64_t(1) << Fraction));
    if (!Double) Significand = B.CreateZExt(Significand, B.getInt64Ty());
    Value *Left = B.CreateICmpUGE(Power, B.getInt64(Fraction));
    Value *LS = B.CreateSelect(Left, B.CreateSub(Power, B.getInt64(Fraction)), B.getInt64(0));
    Value *RS = B.CreateSelect(Left, B.getInt64(0), B.CreateSub(B.getInt64(Fraction), Power));
    Value *Magnitude = B.CreateSelect(Left, B.CreateShl(Significand, LS), B.CreateLShr(Significand, RS));
    Magnitude = B.CreateSelect(B.CreateICmpULT(Exponent, BitsConstant(Bias)), B.getInt64(0), Magnitude);
    Value *Result = Signed ? B.CreateSelect(Negative, B.CreateNeg(Magnitude), Magnitude) : Magnitude;
    Value *Limit = BitsConstant(uint64_t(Bias + (Signed ? 63 : 64)) << Fraction);
    if (Raw) {
      // These exact boundaries are for F32/F64 -> I64 only: neither source
      // has a representable value between -2^63-1 and -2^63. Unsigned casts
      // still admit negative fractions strictly above -1, truncating to zero.
      Value *ValidNegative = Signed ? B.CreateICmpULE(MagnitudeBits, Limit) :
          B.CreateICmpULT(MagnitudeBits, BitsConstant(uint64_t(Bias) << Fraction));
      Value *Valid = B.CreateSelect(Negative, ValidNegative, B.CreateICmpULT(MagnitudeBits, Limit));
      return B.CreateSelect(Valid, Result, PoisonValue::get(I.getType()));
    }
    Value *Clamped = Signed ? B.CreateSelect(Negative, B.getInt64(uint64_t(1) << 63),
                                                    B.getInt64((uint64_t(1) << 63) - 1)) :
                             B.getInt64(~uint64_t(0));
    Result = B.CreateSelect(B.CreateICmpUGE(MagnitudeBits, Limit), Clamped, Result);
    if (!Signed) Result = B.CreateSelect(Negative, B.getInt64(0), Result);
    Value *NaN = B.CreateICmpUGT(MagnitudeBits, BitsConstant(uint64_t(2 * Bias + 1) << Fraction));
    return B.CreateSelect(NaN, B.getInt64(0), Result);
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Converted = toFloat(I);
      if (!Converted) Converted = fromFloat(I);
      if (!Converted) continue;
      Converted->takeName(&I);
      I.replaceAllUsesWith(Converted);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// On the WGPU path only oeq, olt, ogt, ole and oge keep their NaN result.
// Naga's SPIR-V frontend writes the unordered comparisons as the ordered WGSL
// operators and both not-equal forms as `!=`, and WGPU's Vulkan backend
// compiles a float `!=` back to the ordered not-equal, which is false for NaN.
bool isMisreadComparison(const Instruction &I) {
  auto *C = dyn_cast<FCmpInst>(&I);
  if (!C) return false;
  switch (C->getPredicate()) {
  case FCmpInst::FCMP_ONE:
  case FCmpInst::FCMP_UEQ:
  case FCmpInst::FCMP_ULT:
  case FCmpInst::FCMP_ULE:
  case FCmpInst::FCMP_UGT:
  case FCmpInst::FCMP_UGE:
  case FCmpInst::FCMP_UNE:
  case FCmpInst::FCMP_ORD:
  case FCmpInst::FCMP_UNO:
    return true;
  default:
    return false;
  }
}

// The same predicate from comparisons that keep their meaning: an unordered
// predicate is the negation of the opposite ordered one and one is olt or ogt.
// F32 NaN tests retain the bit form used by the optional WGSL path. Native
// F16/F64 use OpIsNan, which is legal in Shader (OpOrdered/OpUnordered are not).
Value *orderedForm(Instruction &I) {
  if (!isMisreadComparison(I)) return nullptr;
  auto *C = cast<FCmpInst>(&I);
  IRBuilder<> B(&I);
  Value *X = C->getOperand(0), *Y = C->getOperand(1);
  auto LessOrGreater = [&] {
    return B.CreateOr(B.CreateFCmpOLT(X, Y), B.CreateFCmpOGT(X, Y));
  };
  auto IsNaN = [&](Value *V) -> Value * {
    if (!V->getType()->getScalarType()->isFloatTy())
      return B.CreateIntrinsic(Intrinsic::spv_isnan, {V->getType()}, {V});
    Type *Int = V->getType()->getWithNewType(B.getInt32Ty());
    Value *Magnitude = B.CreateAnd(B.CreateBitCast(V, Int), ConstantInt::get(Int, 0x7fffffff));
    return B.CreateICmpUGT(Magnitude, ConstantInt::get(Int, 0x7f800000));
  };
  switch (C->getPredicate()) {
  case FCmpInst::FCMP_ONE:
    return LessOrGreater();
  case FCmpInst::FCMP_UEQ:
    return B.CreateNot(LessOrGreater());
  case FCmpInst::FCMP_ULT:
    return B.CreateNot(B.CreateFCmpOGE(X, Y));
  case FCmpInst::FCMP_ULE:
    return B.CreateNot(B.CreateFCmpOGT(X, Y));
  case FCmpInst::FCMP_UGT:
    return B.CreateNot(B.CreateFCmpOLE(X, Y));
  case FCmpInst::FCMP_UGE:
    return B.CreateNot(B.CreateFCmpOLT(X, Y));
  case FCmpInst::FCMP_UNE:
    return B.CreateNot(B.CreateFCmpOEQ(X, Y));
  case FCmpInst::FCMP_ORD:
    return B.CreateNot(B.CreateOr(IsNaN(X), IsNaN(Y)));
  case FCmpInst::FCMP_UNO:
    return B.CreateOr(IsNaN(X), IsNaN(Y));
  default:
    return nullptr;
  }
}

// Runs after the last InstCombine and after structurizecfg, either of which
// would fold a negated ordered comparison back into the unordered predicate.
struct FloatCompares : PassInfoMixin<FloatCompares> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Ordered = orderedForm(I);
      if (!Ordered) continue;
      Ordered->takeName(&I);
      I.replaceAllUsesWith(Ordered);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// LLVM's shader backend cannot select a count of leading or trailing zeros.
// GLSL's FindUMsb, which Naga writes as firstLeadingBit, returns the highest
// set bit or -1 for zero, so 31 minus it is the leading count for every input,
// zero included. FindILsb returns the lowest set bit or -1 for zero, and as an
// unsigned value that -1 is above 32, so the smaller of the two is the
// trailing count for every input.
Value *leadingCount32(IRBuilder<> &B, Value *X) {
  Value *High = B.CreateIntrinsic(Intrinsic::spv_firstbituhigh, {X->getType()}, {X});
  return B.CreateSub(ConstantInt::get(X->getType(), 31), High);
}

Value *bitScanForm(Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  if (!Call) return nullptr;
  Intrinsic::ID Scan = Call->getIntrinsicID();
  if (Scan != Intrinsic::ctlz && Scan != Intrinsic::cttz) return nullptr;
  Value *X = Call->getArgOperand(0);
  IRBuilder<> B(&I);
  if (X->getType()->isIntegerTy(64) && Scan == Intrinsic::ctlz) {
    // The scalar wide form survives integer-to-narrow-float codecs, even
    // with native Int64. Keep one input choice for the high-word test and
    // both scans; independent undef choices can invent an impossible count.
    // Both component scans define zero as 32.
    X = B.CreateFreeze(X);
    Value *Low = B.CreateTrunc(X, B.getInt32Ty());
    Value *High = B.CreateTrunc(B.CreateLShr(X, 32), B.getInt32Ty());
    Value *Count = B.CreateSelect(B.CreateICmpEQ(High, B.getInt32(0)),
                                 B.CreateAdd(B.getInt32(32), leadingCount32(B, Low)),
                                 leadingCount32(B, High));
    return B.CreateZExt(Count, X->getType());
  }
  if (!X->getType()->getScalarType()->isIntegerTy(32)) return nullptr;
  if (Scan == Intrinsic::cttz) {
    Value *Low = B.CreateIntrinsic(Intrinsic::spv_firstbitlow, {X->getType()}, {X});
    return B.CreateBinaryIntrinsic(Intrinsic::umin, Low, ConstantInt::get(X->getType(), 32));
  }
  return leadingCount32(B, X);
}

struct BitScans : PassInfoMixin<BitScans> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Scan = bitScanForm(I);
      if (!Scan) continue;
      Scan->takeName(&I);
      I.replaceAllUsesWith(Scan);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// LLVM can fold the three byte lanes of a U24 index into one i24 value.
bool isNarrowInteger(Type *Ty) {
  return Ty->isIntegerTy(8) || Ty->isIntegerTy(16) || Ty->isIntegerTy(24);
}

// Word legalization operates within a function. Direct narrow helper ABIs
// must disappear first; explicit outlining and address escapes stay rejected.
struct InlineNarrow : PassInfoMixin<InlineNarrow> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (Function &F : M) {
      if (F.isDeclaration() || F.use_empty() || F.isVarArg() ||
          F.hasFnAttribute(Attribute::NoInline) ||
          F.hasFnAttribute(Attribute::AlwaysInline)) continue;
      if (!isNarrowInteger(F.getReturnType()) &&
          none_of(F.args(), [](const Argument &A) { return isNarrowInteger(A.getType()); }))
        continue;
      if (!all_of(F.uses(), [&](const Use &U) {
            auto *Call = dyn_cast<CallBase>(U.getUser());
            return Call && Call->isCallee(&U) && Call->getCalledFunction() == &F &&
                   !Call->hasFnAttr(Attribute::NoInline);
          })) continue;
      F.addFnAttr(Attribute::AlwaysInline);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Scalar replacement can compare an ordinary fixed array as one wide integer.
// Materialize shared packing directly: InstCombine's integer-to-vector fold
// requires one-use intermediates, but layout tests reuse both strides and extents.
// This is bit transport, not support for arithmetic at the enclosing width.
struct WideComparisons : PassInfoMixin<WideComparisons> {
  static bool isPacked(Value *V, DenseMap<Value *, bool> &Known) {
    if (auto Found = Known.find(V); Found != Known.end()) return Found->second;
    bool Packed = isa<ConstantInt>(V);
    if (auto *I = dyn_cast<Instruction>(V)) {
      if (auto *Extend = dyn_cast<ZExtInst>(I)) {
        Packed = Extend->getSrcTy()->getIntegerBitWidth() <= 32;
      } else if (I->getOpcode() == Instruction::Or) {
        Packed = isPacked(I->getOperand(0), Known) && isPacked(I->getOperand(1), Known);
      } else if (I->getOpcode() == Instruction::Shl) {
        auto *Shift = dyn_cast<ConstantInt>(I->getOperand(1));
        Packed = Shift && Shift->getValue().ult(I->getType()->getIntegerBitWidth()) &&
                 Shift->getZExtValue() % 32 == 0 && isPacked(I->getOperand(0), Known);
      }
    }
    Known[V] = Packed;
    return Packed;
  }

  // Build at the original definition, so comparisons in different branches
  // share a representation that dominates them all. Each narrow source is read
  // once; unknown wide choices and existing freezes stay whole on the fallback.
  static Value *packed(Value *V, DenseMap<Value *, Value *> &Known) {
    if (auto Found = Known.find(V); Found != Known.end()) return Found->second;
    unsigned Words = V->getType()->getIntegerBitWidth() / 32;
    auto *Vector = FixedVectorType::get(Type::getInt32Ty(V->getContext()), Words);
    if (auto *C = dyn_cast<ConstantInt>(V)) return ConstantExpr::getBitCast(C, Vector);
    auto *I = cast<Instruction>(V);
    IRBuilder<> B(I);
    B.SetCurrentDebugLocation(I->getDebugLoc());
    Value *Result;
    if (isa<ZExtInst>(I)) {
      Result = B.CreateInsertElement(Constant::getNullValue(Vector),
          B.CreateZExtOrTrunc(I->getOperand(0), B.getInt32Ty()), uint64_t(0));
    } else if (I->getOpcode() == Instruction::Or) {
      Result = B.CreateOr(packed(I->getOperand(0), Known), packed(I->getOperand(1), Known));
    } else {
      unsigned Shift = cast<ConstantInt>(I->getOperand(1))->getZExtValue() / 32;
      SmallVector<int, 4> Mask;
      for (unsigned Word = 0; Word < Words; ++Word)
        Mask.push_back(Word < Shift ? Words : Word - Shift);
      Result = B.CreateShuffleVector(packed(I->getOperand(0), Known),
                                     Constant::getNullValue(Vector), Mask);
    }
    Known[V] = Result;
    return Result;
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (!F.getDataLayout().isLittleEndian()) return PreservedAnalyses::all();
    DenseMap<Value *, bool> Forms;
    DenseMap<Value *, Value *> Packed;
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *Compare = dyn_cast<ICmpInst>(&I);
      if (!Compare || !Compare->isEquality()) continue;
      auto *Integer = dyn_cast<IntegerType>(Compare->getOperand(0)->getType());
      if (!Integer || Integer->getBitWidth() <= 64 || Integer->getBitWidth() > 128)
        continue;
      IRBuilder<> B(Compare);
      B.SetCurrentDebugLocation(Compare->getDebugLoc());
      unsigned Words = (Integer->getBitWidth() + 31) / 32;
      auto *WordVector = FixedVectorType::get(B.getInt32Ty(), Words);
      auto Stable = [&](Value *Bits) {
        if (Integer->getBitWidth() % 32 == 0 && isPacked(Bits, Forms))
          return B.CreateFreeze(packed(Bits, Packed));
        Bits = B.CreateZExtOrTrunc(Bits, B.getIntNTy(Words * 32));
        // Read an unrecognized whole choice once before exposing its words.
        // Independently chosen words could combine distinct undef alternatives.
        // Any unsupported wide graph remains subject to final verification.
        return B.CreateFreeze(B.CreateBitCast(Bits, WordVector));
      };
      Value *Left = Stable(Compare->getOperand(0));
      Value *Right = Stable(Compare->getOperand(1));
      Value *Equal = B.getTrue();
      for (unsigned Word = 0; Word < Words; ++Word) {
        Equal = B.CreateAnd(Equal, B.CreateICmpEQ(
            B.CreateExtractElement(Left, Word), B.CreateExtractElement(Right, Word)));
      }
      I.replaceAllUsesWith(Compare->getPredicate() == ICmpInst::ICMP_EQ
                              ? Equal : B.CreateNot(Equal));
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// LLVM can repack scalarized packet lanes as vector/integer bitcasts after
// the access stage. Expose their bits after the last InstCombine, so scalar
// replacement and word legalization can follow an ordinary packed loop.
// This is bit transport: it does not convert floating values numerically or
// add arithmetic support for the enclosing integer width.
struct PackedVectors : PassInfoMixin<PackedVectors> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    if (!DL.isLittleEndian()) return PreservedAnalyses::all();
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *Cast = dyn_cast<BitCastInst>(&I);
      if (!Cast) continue;
      auto *Source = dyn_cast<FixedVectorType>(Cast->getSrcTy());
      auto *Target = dyn_cast<FixedVectorType>(Cast->getDestTy());
      if (bool(Source) == bool(Target)) continue;
      auto *Integer = dyn_cast<IntegerType>(Source ? Cast->getDestTy() : Cast->getSrcTy());
      if (!Integer || (Integer->getBitWidth() != 32 && Integer->getBitWidth() != 64 &&
                       Integer->getBitWidth() != 128)) continue;
      FixedVectorType *Vector = Source ? Source : Target;
      Type *Element = Vector->getElementType();
      if (!Element->isIntegerTy(8) && !Element->isIntegerTy(16) &&
          !Element->isIntegerTy(32) && !Element->isHalfTy() && !Element->isFloatTy()) continue;
      unsigned Bits = DL.getTypeSizeInBits(Element).getFixedValue();
      IRBuilder<InstSimplifyFolder> B(I.getContext(), InstSimplifyFolder(DL));
      B.SetInsertPoint(&I);
      B.SetCurrentDebugLocation(I.getDebugLoc());
      Value *Input = Cast->getOperand(0);
      Value *Result = Source ? static_cast<Value *>(ConstantInt::get(Integer, 0)) : PoisonValue::get(Vector);
      for (unsigned Lane = 0; Lane != Vector->getNumElements(); ++Lane) {
        unsigned Shift = Lane * Bits;
        if (Source) {
          Value *Piece = B.CreateExtractElement(Input, B.getInt32(Lane));
          if (!Element->isIntegerTy()) Piece = B.CreateBitCast(Piece, B.getIntNTy(Bits));
          Piece = B.CreateZExtOrTrunc(Piece, Integer);
          if (Shift) Piece = B.CreateShl(Piece, Shift);
          Result = B.CreateOr(Result, Piece);
        } else {
          Value *Piece = Shift ? B.CreateLShr(Input, Shift) : Input;
          Piece = B.CreateZExtOrTrunc(Piece, B.getIntNTy(Bits));
          if (!Element->isIntegerTy()) Piece = B.CreateBitCast(Piece, Element);
          Result = B.CreateInsertElement(Result, Piece, B.getInt32(Lane));
        }
      }
      I.replaceAllUsesWith(Result);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// The scalarizer can leave byte lanes extracted from a storage word. Preserve
// their exact bit positions; other vector forms keep their existing rejection.
bool isWordByteExtract(const Instruction &I) {
  auto *Extract = dyn_cast<ExtractElementInst>(&I);
  if (!Extract || !Extract->getType()->isIntegerTy(8) ||
      !I.getModule()->getDataLayout().isLittleEndian()) return false;
  auto *Bits = dyn_cast<BitCastInst>(Extract->getVectorOperand());
  auto *Lane = dyn_cast<ConstantInt>(Extract->getIndexOperand());
  auto *Vector = dyn_cast<FixedVectorType>(Extract->getVectorOperandType());
  return Bits && Bits->getSrcTy()->isIntegerTy(32) && Vector &&
         Vector->getNumElements() == 4 && Lane && Lane->getValue().ult(4);
}

// The sixteen bits of a `half` on their way between a resource word and the
// value: the only 16-bit integers a record lowered for the type holds. A
// truncated word only becomes the `half`, and a `half`'s bits only widen to a
// word; any other use is narrow arithmetic, which no record has.
bool isHalfBitsShape(const Instruction &I) {
  if (!I.getType()->isIntegerTy(16)) return false;
  if (auto *Cast = dyn_cast<BitCastInst>(&I))
    return Cast->getSrcTy()->isHalfTy() &&
           all_of(I.users(), [](const User *U) { return isa<ZExtInst>(U); });
  return isa<TruncInst>(I) && all_of(I.users(), [](const User *U) {
    auto *Cast = dyn_cast<BitCastInst>(U);
    return Cast && Cast->getType()->isHalfTy();
  });
}

// Whether the narrow stage computes this subword value as a word.
bool hasWordForm(const Instruction &I) {
  if (!isNarrowInteger(I.getType()) || isHalfBitsShape(I)) return false;
  Type *Source = I.getNumOperands() ? I.getOperand(0)->getType() : nullptr;
  switch (I.getOpcode()) {
  case Instruction::ExtractElement:
    return isWordByteExtract(I);
  case Instruction::Trunc:
    return Source->isIntegerTy(32) || Source->isIntegerTy(64) || isNarrowInteger(Source);
  case Instruction::ZExt:
  case Instruction::SExt:
    return Source->isIntegerTy(1) || isNarrowInteger(Source);
  case Instruction::Add:
  case Instruction::Sub:
  case Instruction::Mul:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
  case Instruction::UDiv:
  case Instruction::URem:
  case Instruction::SDiv:
  case Instruction::SRem:
  case Instruction::Select:
  case Instruction::PHI:
  case Instruction::Freeze:
    return true;
  case Instruction::Call:
    if (auto *Call = dyn_cast<IntrinsicInst>(&I))
      switch (Call->getIntrinsicID()) {
      case Intrinsic::abs:
      case Intrinsic::smax:
      case Intrinsic::smin:
      case Intrinsic::umax:
      case Intrinsic::umin:
        return true;
      // A three-way comparison's sides have a type of their own.
      case Intrinsic::scmp:
      case Intrinsic::ucmp:
        return Source->isIntegerTy(32) || isNarrowInteger(Source);
      // The signed stage preserves the floating source type when writing the
      // word conversion. Clamp that result without an intermediate F32 round.
      case Intrinsic::fptoui_sat:
      case Intrinsic::fptosi_sat:
        return Source->isFloatTy() || Source->isDoubleTy();
      default:
        break;
      }
    return false;
  default:
    return false;
  }
}

// The portable profile has no 8-, 16- or 24-bit integer arithmetic.
// LLVM narrows a 32-bit word wherever only its low bits
// matter: a one-byte enum read from a storage word, the byte an integer
// operation stores, the small result of a comparison. This stage carries each
// such value as a word whose upper bits are zero and applies the operation to
// the words, before the signed stage, which then takes the signed forms it
// writes. The bits of a `half` keep their type, and a value or use with no
// word form here keeps the narrow type for Verify to reject.
struct NarrowIntegers : PassInfoMixin<NarrowIntegers> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    // Operands are lowered before their users: definitions dominate uses,
    // and a loop's values reach back only through PHI nodes.
    SmallVector<Instruction *, 16> Narrow;
    ReversePostOrderTraversal<Function *> Order(&F);
    for (BasicBlock *Block : Order)
      for (Instruction &I : *Block)
        if (hasWordForm(I)) Narrow.push_back(&I);
    if (Narrow.empty()) return PreservedAnalyses::all();

    Type *Word = Type::getInt32Ty(F.getContext());
    DenseMap<Value *, Value *> Words;
    auto Mask = [&](Type *Ty) {
      return ConstantInt::get(Word, (uint64_t(1) << Ty->getIntegerBitWidth()) - 1);
    };
    // A narrow operand as a word: its value in the low bits, zeros above.
    auto WordOf = [&](Value *V, IRBuilder<> &B) -> Value * {
      if (auto *K = dyn_cast<ConstantInt>(V)) return ConstantInt::get(Word, K->getZExtValue());
      if (isa<PoisonValue>(V)) return PoisonValue::get(Word);
      if (Value *Lowered = Words.lookup(V)) return Lowered;
      return B.CreateZExt(V, Word);
    };
    // The signed value a word holds for `Ty`: flipping the sign bit and
    // subtracting it again extends it through the upper bits.
    auto Signed = [&](Value *V, Type *Ty, IRBuilder<> &B) {
      Value *Sign = ConstantInt::get(Word, uint64_t(1) << (Ty->getIntegerBitWidth() - 1));
      return B.CreateSub(B.CreateXor(V, Sign), Sign);
    };

    for (Instruction *I : Narrow)
      if (auto *P = dyn_cast<PHINode>(I))
        Words[P] = PHINode::Create(Word, P->getNumIncomingValues(), "", P->getIterator());
    for (Instruction *I : Narrow) {
      if (isa<PHINode>(I)) continue;
      IRBuilder<> B(I);
      Type *Ty = I->getType();
      auto Low = [&](Value *V) { return B.CreateAnd(V, Mask(Ty)); };
      auto Operand = [&](unsigned Index) { return WordOf(I->getOperand(Index), B); };
      auto SignedOperand = [&](unsigned Index) {
        return Signed(Operand(Index), I->getOperand(Index)->getType(), B);
      };
      auto Binary = [&](Value *Left, Value *Right) {
        return B.CreateBinOp(Instruction::BinaryOps(I->getOpcode()), Left, Right);
      };
      Value *Lowered = nullptr;
      switch (I->getOpcode()) {
      case Instruction::ExtractElement: {
        auto *Extract = cast<ExtractElementInst>(I);
        auto *Bits = cast<BitCastInst>(Extract->getVectorOperand());
        unsigned Lane = cast<ConstantInt>(Extract->getIndexOperand())->getZExtValue();
        Lowered = Low(B.CreateLShr(Bits->getOperand(0), Lane * 8));
        break;
      }
      case Instruction::Trunc: {
        Value *X = I->getOperand(0);
        Lowered = Low(isNarrowInteger(X->getType()) ? WordOf(X, B) : B.CreateTrunc(X, Word));
        break;
      }
      case Instruction::ZExt: {
        Value *X = I->getOperand(0);
        Lowered = X->getType()->isIntegerTy(1) ? B.CreateZExt(X, Word) : WordOf(X, B);
        break;
      }
      case Instruction::SExt: {
        Value *X = I->getOperand(0);
        Lowered = X->getType()->isIntegerTy(1)
            ? B.CreateSelect(X, Mask(Ty), ConstantInt::get(Word, 0))
            : Low(SignedOperand(0));
        break;
      }
      case Instruction::Add:
      case Instruction::Sub:
      case Instruction::Mul:
      case Instruction::Shl:
        Lowered = Low(Binary(Operand(0), Operand(1)));
        break;
      // Zeros above the value stay zeros.
      case Instruction::And:
      case Instruction::Or:
      case Instruction::Xor:
      case Instruction::LShr:
      case Instruction::UDiv:
      case Instruction::URem:
        Lowered = Binary(Operand(0), Operand(1));
        break;
      case Instruction::AShr:
        Lowered = Low(B.CreateAShr(SignedOperand(0), Operand(1)));
        break;
      case Instruction::SDiv:
      case Instruction::SRem:
        Lowered = Low(Binary(SignedOperand(0), SignedOperand(1)));
        break;
      case Instruction::Select:
        Lowered = B.CreateSelect(I->getOperand(0), Operand(1), Operand(2));
        break;
      // Freezing a poison word may set any of its bits.
      case Instruction::Freeze:
        Lowered = Low(B.CreateFreeze(Operand(0)));
        break;
      default: {
        auto ID = cast<IntrinsicInst>(I)->getIntrinsicID();
        if (ID == Intrinsic::scmp || ID == Intrinsic::ucmp) {
          // Minus one, zero or one: all ones in the narrow type when less.
          bool IsSigned = ID == Intrinsic::scmp;
          auto Side = [&](unsigned Index) -> Value * {
            if (!isNarrowInteger(I->getOperand(Index)->getType())) return I->getOperand(Index);
            return IsSigned ? SignedOperand(Index) : Operand(Index);
          };
          Value *Left = Side(0), *Right = Side(1);
          Value *Less = IsSigned ? B.CreateICmpSLT(Left, Right) : B.CreateICmpULT(Left, Right);
          Value *Greater = IsSigned ? B.CreateICmpSGT(Left, Right) : B.CreateICmpUGT(Left, Right);
          Lowered = B.CreateSelect(Less, Mask(Ty), B.CreateZExt(Greater, Word));
        } else if (ID == Intrinsic::fptoui_sat || ID == Intrinsic::fptosi_sat) {
          // Saturating to a word and clamping the word to the narrow range is
          // the narrow saturation: both clamps keep order, and a NaN is zero
          // in each range.
          Value *X = I->getOperand(0);
          Value *Wide = B.CreateIntrinsic(ID, {Word, X->getType()}, {X});
          uint64_t Top = uint64_t(1) << (Ty->getIntegerBitWidth() - 1);
          if (ID == Intrinsic::fptoui_sat)
            Lowered = B.CreateBinaryIntrinsic(Intrinsic::umin, Wide, Mask(Ty));
          else
            Lowered = Low(B.CreateBinaryIntrinsic(
                Intrinsic::smin,
                B.CreateBinaryIntrinsic(Intrinsic::smax, Wide,
                                        ConstantInt::getSigned(Word, -int64_t(Top))),
                ConstantInt::get(Word, Top - 1)));
        } else if (ID == Intrinsic::umax || ID == Intrinsic::umin)
          Lowered = B.CreateBinaryIntrinsic(ID, Operand(0), Operand(1));
        else if (ID == Intrinsic::abs)
          // The narrow minimum's magnitude fits the word and keeps its bits.
          Lowered = Low(B.CreateBinaryIntrinsic(ID, SignedOperand(0), B.getFalse()));
        else
          Lowered = Low(B.CreateBinaryIntrinsic(ID, SignedOperand(0), SignedOperand(1)));
      }
      }
      Words[I] = Lowered;
    }
    for (Instruction *I : Narrow)
      if (auto *P = dyn_cast<PHINode>(I)) {
        auto *Lowered = cast<PHINode>(Words[P]);
        for (unsigned Index = 0; Index < P->getNumIncomingValues(); ++Index) {
          BasicBlock *From = P->getIncomingBlock(Index);
          IRBuilder<> B(From->getTerminator());
          Lowered->addIncoming(WordOf(P->getIncomingValue(Index), B), From);
        }
      }

    // Every other user of a lowered value takes its word.
    SmallVector<Instruction *, 16> Users;
    for (Instruction &I : instructions(F))
      if (!Words.contains(&I) &&
          any_of(I.operands(), [&](const Use &U) { return Words.contains(U.get()); }))
        Users.push_back(&I);
    for (Instruction *I : Users) {
      IRBuilder<> B(I);
      Value *X = I->getOperand(0);
      Value *Lowered = nullptr;
      if (auto *S = dyn_cast<SwitchInst>(I)) {
        auto *Wide = B.CreateSwitch(WordOf(S->getCondition(), B), S->getDefaultDest(),
                                    S->getNumCases());
        for (auto &Case : S->cases())
          Wide->addCase(B.getInt32(uint32_t(Case.getCaseValue()->getZExtValue())),
                        Case.getCaseSuccessor());
        S->eraseFromParent();
        continue;
      } else if (isa<ZExtInst>(I)) {
        Lowered = B.CreateZExt(WordOf(X, B), I->getType());
      } else if (isa<SExtInst>(I)) {
        Lowered = B.CreateSExt(Signed(WordOf(X, B), X->getType(), B), I->getType());
      } else if (isa<TruncInst>(I)) {
        Lowered = B.CreateTrunc(WordOf(X, B), I->getType());
      } else if (isa<UIToFPInst>(I)) {
        Lowered = B.CreateUIToFP(WordOf(X, B), I->getType());
      } else if (isa<SIToFPInst>(I)) {
        Lowered = B.CreateSIToFP(Signed(WordOf(X, B), X->getType(), B), I->getType());
      } else if (auto *C = dyn_cast<ICmpInst>(I)) {
        Value *Sides[2];
        for (unsigned Index = 0; Index < 2; ++Index) {
          Value *Side = WordOf(C->getOperand(Index), B);
          Sides[Index] = C->isSigned() ? Signed(Side, X->getType(), B) : Side;
        }
        Lowered = B.CreateICmp(C->getPredicate(), Sides[0], Sides[1]);
      } else {
        // No word form: the user takes the narrow value back.
        for (Use &U : I->operands())
          if (Value *Narrowed = Words.lookup(U.get()))
            U.set(B.CreateTrunc(Narrowed, U->getType()));
        continue;
      }
      if (auto *Fresh = dyn_cast<Instruction>(Lowered); Fresh && !Fresh->hasName())
        Fresh->takeName(I);
      I->replaceAllUsesWith(Lowered);
      I->eraseFromParent();
    }
    // What still names a lowered value is another one, erased with it.
    for (Instruction *I : Narrow) I->replaceAllUsesWith(PoisonValue::get(I->getType()));
    for (Instruction *I : Narrow) I->eraseFromParent();
    return PreservedAnalyses::none();
  }
};

// LLVM's shader backend cannot select minimumnum and maximumnum. GLSL's NMin
// and NMax, which it writes for minnum and maxnum, return the other operand
// when one is a NaN, quiet or signaling, as the two do. They leave the order
// of the zeros unspecified, so only a call that does not ask for that order
// is rewritten; nothing folds the call after this stage.
Value *numberExtremum(Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  if (!Call || !Call->hasNoSignedZeros()) return nullptr;
  Intrinsic::ID ID;
  switch (Call->getIntrinsicID()) {
  case Intrinsic::minimumnum:
    ID = Intrinsic::minnum;
    break;
  case Intrinsic::maximumnum:
    ID = Intrinsic::maxnum;
    break;
  default:
    return nullptr;
  }
  IRBuilder<> B(&I);
  return B.CreateBinaryIntrinsic(ID, Call->getArgOperand(0), Call->getArgOperand(1), Call);
}

struct FloatExtrema : PassInfoMixin<FloatExtrema> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Extremum = numberExtremum(I);
      if (!Extremum) continue;
      Extremum->takeName(&I);
      I.replaceAllUsesWith(Extremum);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// GLSL's Round, which LLVM's shader backend writes for llvm.round, rounds a tie
// in a direction the implementation chooses; llvm.round rounds it away from
// zero. The truncated operand is exact and so is its difference from the
// operand, which is zero wherever the operand has no fraction bits. Half or
// more of a unit moves the truncated value one away from zero; adding nothing
// otherwise keeps a negative zero. A NaN operand fails both comparisons and
// stays the truncated NaN, and an infinity leaves a NaN difference and stays.
Value *roundTiesAway(Instruction &I) {
  auto *Call = dyn_cast<IntrinsicInst>(&I);
  if (!Call || Call->getIntrinsicID() != Intrinsic::round) return nullptr;
  IRBuilder<> B(&I);
  Value *X = Call->getArgOperand(0);
  Type *Ty = X->getType();
  Value *Whole = B.CreateUnaryIntrinsic(Intrinsic::trunc, X);
  Value *Rest = B.CreateFSub(X, Whole);
  Value *Above = B.CreateFAdd(Whole, ConstantFP::get(Ty, 1.0));
  Value *Below = B.CreateFSub(Whole, ConstantFP::get(Ty, 1.0));
  Value *Down = B.CreateSelect(B.CreateFCmpOLE(Rest, ConstantFP::get(Ty, -0.5)), Below, Whole);
  return B.CreateSelect(B.CreateFCmpOGE(Rest, ConstantFP::get(Ty, 0.5)), Above, Down);
}

// LLVM's shader selector does not lower F64 copysign. Transport its bits
// directly, preserving zeros and NaN payload/quiet bits without native Int64.
struct FloatCopysign : PassInfoMixin<FloatCopysign> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (!F.getDataLayout().isLittleEndian()) return PreservedAnalyses::all();
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *Call = dyn_cast<IntrinsicInst>(&I);
      if (!Call || Call->getIntrinsicID() != Intrinsic::copysign || !I.getType()->isDoubleTy())
        continue;
      IRBuilder<> B(&I);
      B.SetCurrentDebugLocation(I.getDebugLoc());
      auto *Words = FixedVectorType::get(B.getInt32Ty(), 2);
      // The magnitude supplies both words; choose it once before reading them.
      Value *Magnitude = B.CreateBitCast(B.CreateFreeze(Call->getArgOperand(0)), Words);
      Value *Sign = B.CreateBitCast(Call->getArgOperand(1), Words);
      Value *High = B.CreateOr(B.CreateAnd(B.CreateExtractElement(Magnitude, B.getInt32(1)), 0x7fffffff),
          B.CreateAnd(B.CreateExtractElement(Sign, B.getInt32(1)), 0x80000000));
      Value *Result = B.CreateBitCast(B.CreateInsertElement(Magnitude, High, B.getInt32(1)), I.getType());
      I.replaceAllUsesWith(Result);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

struct FloatRounding : PassInfoMixin<FloatRounding> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Rounded = roundTiesAway(I);
      if (!Rounded) continue;
      Rounded->takeName(&I);
      I.replaceAllUsesWith(Rounded);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A record without 64-bit integers still divides by a prepared multiplier,
// which takes the upper word of a 32-bit product. LLVM writes that as a
// widened multiply and folds every 32-bit spelling of it back into that form,
// so the donor cannot avoid it. After the last InstCombine this stage computes
// the upper word from half-width limbs: their product fits a word,
// and so does each partial sum, which adds at most a half-width carry to a product
// of at most (2^half - 1)^2. This also supplies the upper 64 bits of a
// 64-bit product before WordPairs lowers its arithmetic, when needed.
template <typename Folder>
Value *upperProductWord(IRBuilder<Folder> &B, Value *X, Value *Y) {
  unsigned Bits = X->getType()->getIntegerBitWidth(), Half = Bits / 2;
  auto Low = [&](Value *V) { return B.CreateAnd(V, APInt::getLowBitsSet(Bits, Half)); };
  auto High = [&](Value *V) { return B.CreateLShr(V, Half); };
  Value *XLow = Low(X), *XHigh = High(X), *YLow = Low(Y), *YHigh = High(Y);
  Value *Middle = B.CreateAdd(B.CreateMul(XHigh, YLow), High(B.CreateMul(XLow, YLow)));
  Value *Cross = B.CreateAdd(B.CreateMul(XLow, YHigh), Low(Middle));
  return B.CreateAdd(B.CreateAdd(B.CreateMul(XHigh, YHigh), High(Middle)), High(Cross));
}

Value *upperWordFromHalves(Instruction &I) {
  using namespace PatternMatch;
  Value *X, *Wide;
  if (!isa<TruncInst>(I) || !I.getType()->isIntegerTy(32) ||
      !I.getOperand(0)->getType()->isIntegerTy(64) ||
      !match(&I, m_Trunc(m_LShr(m_c_Mul(m_ZExt(m_Value(X)), m_Value(Wide)), m_SpecificInt(32)))) ||
      !X->getType()->isIntegerTy(32))
    return nullptr;
  Value *Y;
  if (auto *K = dyn_cast<ConstantInt>(Wide); K && K->getValue().getActiveBits() <= 32)
    Y = ConstantInt::get(I.getType(), K->getZExtValue());
  else if (auto *Z = dyn_cast<ZExtInst>(Wide); Z && Z->getSrcTy()->isIntegerTy(32))
    Y = Z->getOperand(0);
  else
    return nullptr;
  IRBuilder<> B(&I);
  return upperProductWord(B, X, Y);
}

struct MultiplyHigh : PassInfoMixin<MultiplyHigh> {
  uint32_t Native;
  explicit MultiplyHigh(uint32_t Native) : Native(Native) {}

  // A high product can feed another high product without an intervening
  // truncation. Prove the entire I128 graph fits U64 before materializing it;
  // nuw alone, arbitrary wide freezes and low-half users prove no such fact.
  struct HighProducts {
    DenseMap<Value *, bool> Allowed;
    DenseMap<Value *, WeakTrackingVH> Words;

    static BinaryOperator *product(Value *V) {
      auto *Shift = dyn_cast<BinaryOperator>(V);
      if (!Shift || Shift->getOpcode() != Instruction::LShr || !V->getType()->isIntegerTy(128))
        return nullptr;
      auto *Amount = dyn_cast<ConstantInt>(Shift->getOperand(1));
      if (!Amount || Amount->getValue().ult(64) || Amount->getValue().uge(128)) return nullptr;
      auto *Mul = dyn_cast<BinaryOperator>(Shift->getOperand(0));
      return Mul && Mul->getOpcode() == Instruction::Mul ? Mul : nullptr;
    }

    bool allowed(Value *V) {
      if (auto It = Allowed.find(V); It != Allowed.end()) return It->second;
      bool Fits = false;
      if (V->getType()->isIntegerTy(128)) {
        if (auto *K = dyn_cast<ConstantInt>(V)) Fits = K->getValue().getActiveBits() <= 64;
        else if (auto *Z = dyn_cast<ZExtInst>(V)) Fits = Z->getSrcTy()->isIntegerTy(64);
        else if (auto *Mul = product(V)) Fits = allowed(Mul->getOperand(0)) && allowed(Mul->getOperand(1));
      }
      Allowed[V] = Fits;
      return Fits;
    }

    Value *word(Value *V) {
      if (auto It = Words.find(V); It != Words.end()) return It->second;
      if (auto *K = dyn_cast<ConstantInt>(V))
        return ConstantInt::get(Type::getInt64Ty(V->getContext()), K->getZExtValue());
      auto *I = cast<Instruction>(V);
      // Definitions dominate every shared consumer, including other branches.
      IRBuilder<> B(I);
      B.SetCurrentDebugLocation(I->getDebugLoc());
      Value *Result;
      if (auto *Z = dyn_cast<ZExtInst>(I)) {
        // One choice supplies both halves and every use of this wide leaf.
        Result = B.CreateFreeze(Z->getOperand(0));
      } else {
        auto *Mul = product(V);
        Value *X = word(Mul->getOperand(0)), *Y = word(Mul->getOperand(1));
        Result = upperProductWord(B, X, Y);
        unsigned Extra = cast<ConstantInt>(I->getOperand(1))->getZExtValue() - 64;
        if (Extra) Result = B.CreateLShr(Result, Extra);
      }
      Words[V] = Result;
      return Result;
    }
  };

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    HighProducts Products;
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Upper = nullptr;
      if (isa<TruncInst>(I) && I.getType()->isIntegerTy(64) &&
          HighProducts::product(I.getOperand(0)) && Products.allowed(I.getOperand(0)))
        Upper = Products.word(I.getOperand(0));
      else if (!has(Native, NativeInt64))
        Upper = upperWordFromHalves(I);
      if (!Upper) continue;
      Upper->takeName(&I);
      I.replaceAllUsesWith(Upper);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

constexpr StringLiteral WordDivisionTag = "clumsy.spirv.word-division";

// Only a declaration is created while walking a function's value graph. Its
// body and inlining belong to the module stage after every word PHI is closed.
Function *wordDivision(Module &M) {
  auto &C = M.getContext();
  Type *Word = Type::getInt32Ty(C);
  auto *Signature = FunctionType::get(FixedVectorType::get(Word, 4),
                                      {Word, Word, Word, Word}, false);
  for (Function &F : M)
    if (F.hasFnAttribute(WordDivisionTag) && F.getFunctionType() == Signature)
      return &F;
  auto *F = Function::Create(Signature, GlobalValue::ExternalLinkage,
                             "__clumsy_spv_udivmod_words", M);
  F->addFnAttr(WordDivisionTag);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::WillReturn);
  F->setMemoryEffects(MemoryEffects::none());
  return F;
}

// Tags, RNG seeds and logical counters retain all 64 bits in a portable
// record. Follow a comparison or truncation through the supported arithmetic
// and control flow to the words and constants it is built from. Validate the
// whole operand graph before building any word PHIs: an unsupported backedge
// must leave the original graph intact for Verify to refuse. A record lowered
// for 64-bit integers keeps the wide form.
struct WordPairs : PassInfoMixin<WordPairs> {
  using Pair = std::pair<Value *, Value *>;
  using Builder = IRBuilder<InstSimplifyFolder>;
  // A PHI's backedge can reach a truncation that will be replaced later.
  // Track replacements of the words as well as sharing their computation.
  using Pairs = DenseMap<Value *, std::pair<WeakTrackingVH, WeakTrackingVH>>;
  uint32_t Native;
  explicit WordPairs(uint32_t Native) : Native(Native) {}

  // Normalize demonstrated wide intrinsics into the same value graph as
  // ordinary arithmetic. Freezing repeated operands keeps an undef choice
  // consistent across the comparison and selected value.
  static Value *intrinsicForm(Instruction &I) {
    auto *Call = dyn_cast<IntrinsicInst>(&I);
    if (!Call || !Call->getType()->isIntegerTy(64)) return nullptr;
    Intrinsic::ID ID = Call->getIntrinsicID();
    bool ThreeWay = ID == Intrinsic::scmp || ID == Intrinsic::ucmp;
    if (ID != Intrinsic::abs && ID != Intrinsic::smin && ID != Intrinsic::smax && !ThreeWay)
      return nullptr;
    // Three-way result and operand widths are independently overloaded.
    if (ThreeWay && !Call->getArgOperand(0)->getType()->isIntegerTy(64)) return nullptr;
    IRBuilder<> B(&I);
    Value *X = B.CreateFreeze(Call->getArgOperand(0));
    if (ID == Intrinsic::abs) {
      Value *Result = B.CreateSelect(B.CreateICmpSLT(X, B.getInt64(0)), B.CreateNeg(X), X);
      if (cast<ConstantInt>(Call->getArgOperand(1))->isOne())
        Result = B.CreateSelect(B.CreateICmpEQ(X, B.getInt64(uint64_t(1) << 63)),
                                PoisonValue::get(I.getType()), Result);
      return Result;
    }
    Value *Y = B.CreateFreeze(Call->getArgOperand(1));
    Value *Less = ID == Intrinsic::ucmp ? B.CreateICmpULT(X, Y) : B.CreateICmpSLT(X, Y);
    if (ThreeWay)
      return B.CreateSelect(Less, B.getInt64(-1), B.CreateZExt(B.CreateICmpNE(X, Y), I.getType()));
    return ID == Intrinsic::smin ? B.CreateSelect(Less, X, Y) : B.CreateSelect(Less, Y, X);
  }

  static bool supported(Value *Root, const Pairs &Known) {
    SmallPtrSet<Value *, 32> Seen;
    SmallVector<Value *, 32> Pending{Root};
    while (!Pending.empty()) {
      Value *V = Pending.pop_back_val();
      if (Known.contains(V) || !Seen.insert(V).second) continue;
      if (isa<ConstantInt>(V) || isa<UndefValue>(V)) continue;
      auto *I = dyn_cast<Instruction>(V);
      if (!I) return false;
      switch (I->getOpcode()) {
      case Instruction::BitCast:
        if (!I->getOperand(0)->getType()->isDoubleTy()) return false;
        break;
      case Instruction::ZExt:
      case Instruction::SExt:
        if (!I->getOperand(0)->getType()->isIntegerTy(32) &&
            !I->getOperand(0)->getType()->isIntegerTy(1))
          return false;
        break;
      case Instruction::Freeze:
        Pending.push_back(I->getOperand(0));
        break;
      case Instruction::Add:
      case Instruction::Sub:
      case Instruction::Mul:
      case Instruction::UDiv:
      case Instruction::URem:
      case Instruction::SDiv:
      case Instruction::SRem:
      case Instruction::And:
      case Instruction::Or:
      case Instruction::Xor:
        Pending.push_back(I->getOperand(0));
        Pending.push_back(I->getOperand(1));
        break;
      case Instruction::Shl:
      case Instruction::LShr:
      case Instruction::AShr: {
        auto *Amount = dyn_cast<ConstantInt>(I->getOperand(1));
        if (Amount && Amount->getValue().uge(64)) return false;
        Pending.push_back(I->getOperand(0));
        if (!Amount) Pending.push_back(I->getOperand(1));
        break;
      }
      case Instruction::Select:
        if (!I->getOperand(0)->getType()->isIntegerTy(1)) return false;
        Pending.push_back(I->getOperand(1));
        Pending.push_back(I->getOperand(2));
        break;
      case Instruction::PHI:
        for (Value *Incoming : cast<PHINode>(I)->incoming_values())
          Pending.push_back(Incoming);
        break;
      default:
        return false;
      }
    }
    return true;
  }

  template <typename Folder>
  static Pair shiftLeft(IRBuilder<Folder> &B, Pair X, Value *Amount) {
    Value *Within = B.CreateAnd(Amount, 31);
    Value *Upper = B.CreateICmpUGE(Amount, B.getInt32(32));
    Value *Low = B.CreateShl(X.first, Within);
    // Two shifts leave no entering bits at zero without shifting by 32.
    Value *Entering = B.CreateLShr(B.CreateLShr(X.first, 1), B.CreateXor(Within, 31));
    Value *High = B.CreateOr(B.CreateShl(X.second, Within), Entering);
    return {B.CreateSelect(Upper, B.getInt32(0), Low), B.CreateSelect(Upper, Low, High)};
  }

  template <typename Folder>
  static Pair calculate(Instruction &I, IRBuilder<Folder> &B, Pairs &Known,
                        const DataLayout &DL, unsigned &OpenPHIs) {
    IntegerType *Word = B.getInt32Ty();
    Value *Zero = B.getInt32(0);
    auto Operand = [&](unsigned At) { return words(I.getOperand(At), Known, DL, OpenPHIs); };
    switch (I.getOpcode()) {
    case Instruction::BitCast: {
      // The donor layout is little-endian. SPIR-V permits a scalar/vector
      // bitcast of equal total width without an intermediate Int64 type.
      Value *Bits = B.CreateBitCast(I.getOperand(0), FixedVectorType::get(Word, 2));
      return {B.CreateExtractElement(Bits, B.getInt32(0)),
              B.CreateExtractElement(Bits, B.getInt32(1))};
    }
    case Instruction::ZExt: {
      Value *Source = I.getOperand(0);
      return {Source->getType()->isIntegerTy(32) ? Source : B.CreateZExt(Source, Word), Zero};
    }
    case Instruction::SExt: {
      // Both words must derive from one source choice. Freezing the result
      // words separately cannot repair a sign bit read from another undef
      // choice than the low payload, including the repeated I1 mask.
      Value *Source = B.CreateFreeze(I.getOperand(0));
      if (Source->getType()->isIntegerTy(1)) {
        Value *Mask = B.CreateSub(Zero, B.CreateZExt(Source, Word));
        return {Mask, Mask};
      }
      return {Source, B.CreateSub(Zero, B.CreateLShr(Source, 31))};
    }
    case Instruction::Freeze: {
      auto X = Operand(0);
      // Following a PHI backedge can recursively materialize this same freeze
      // before its outer visit resumes. Reuse that choice: independent freezes
      // of poison need not agree, even when they have identical operands.
      if (auto Found = Known.find(&I); Found != Known.end())
        return {Found->second.first, Found->second.second};
      // Freeze each word once and cache the pair, so all uses see the same
      // choice. A defined wide value retains both of its original words.
      return {B.CreateFreeze(X.first), B.CreateFreeze(X.second)};
    }
    case Instruction::Add: {
      auto X = Operand(0), Y = Operand(1);
      Value *Low = B.CreateAdd(X.first, Y.first);
      Value *Carry = B.CreateZExt(B.CreateICmpULT(Low, X.first), Word);
      return {Low, B.CreateAdd(B.CreateAdd(X.second, Y.second), Carry)};
    }
    case Instruction::Sub: {
      auto X = Operand(0), Y = Operand(1);
      Value *Borrow = B.CreateZExt(B.CreateICmpULT(X.first, Y.first), Word);
      return {B.CreateSub(X.first, Y.first),
              B.CreateSub(B.CreateSub(X.second, Y.second), Borrow)};
    }
    case Instruction::Mul: {
      auto X = Operand(0), Y = Operand(1);
      // Modulo 2^64, the high-high product falls out; the two cross products
      // contribute only their low words. The low-low product supplies both.
      Value *Cross = B.CreateAdd(B.CreateMul(X.second, Y.first),
                                 B.CreateMul(X.first, Y.second));
      return {B.CreateMul(X.first, Y.first),
              B.CreateAdd(upperProductWord(B, X.first, Y.first), Cross)};
    }
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::SDiv:
    case Instruction::SRem: {
      auto X = Operand(0), Y = Operand(1);
      // A PHI backedge may have materialized this division while following
      // an operand. Reuse its call instead of introducing a second loop.
      if (auto Found = Known.find(&I); Found != Known.end())
        return {Found->second.first, Found->second.second};
      bool Signed = I.getOpcode() == Instruction::SDiv || I.getOpcode() == Instruction::SRem;
      bool Remainder = I.getOpcode() == Instruction::URem || I.getOpcode() == Instruction::SRem;
      auto WithSign = [&](Pair V, Value *Negative) -> Pair {
        Value *Low = B.CreateSub(Zero, V.first);
        Value *Borrow = B.CreateZExt(B.CreateICmpNE(V.first, Zero), Word);
        Value *High = B.CreateSub(B.CreateSub(Zero, V.second), Borrow);
        return {B.CreateSelect(Negative, Low, V.first), B.CreateSelect(Negative, High, V.second)};
      };
      Value *XNegative = Signed ? B.CreateICmpSLT(X.second, Zero) : B.getFalse();
      Value *YNegative = Signed ? B.CreateICmpSLT(Y.second, Zero) : B.getFalse();
      Pair A = Signed ? WithSign(X, XNegative) : X;
      Pair D = Signed ? WithSign(Y, YNegative) : Y;
      Value *Both = B.CreateCall(wordDivision(*I.getModule()),
                                 {A.first, A.second, D.first, D.second});
      auto Part = [&](unsigned At) { return B.CreateExtractElement(Both, B.getInt32(At)); };
      Pair Q{Part(0), Part(1)}, R{Part(2), Part(3)};
      Pair Result = Remainder ? R : Q;
      if (Signed)
        Result = WithSign(Result, Remainder ? XNegative : B.CreateXor(XNegative, YNegative));
      Value *Invalid = B.getFalse();
      if (Signed) {
        Value *Minimum = B.CreateAnd(B.CreateICmpEQ(X.first, Zero),
                                     B.CreateICmpEQ(X.second, B.getInt32(0x80000000)));
        Value *MinusOne = B.CreateAnd(B.CreateICmpEQ(Y.first, B.getInt32(-1)),
                                      B.CreateICmpEQ(Y.second, B.getInt32(-1)));
        Invalid = B.CreateAnd(Minimum, MinusOne);
      }
      if (auto *Exact = dyn_cast<PossiblyExactOperator>(&I); Exact && Exact->isExact())
        Invalid = B.CreateOr(Invalid, B.CreateICmpNE(B.CreateOr(R.first, R.second), Zero));
      return {B.CreateSelect(Invalid, PoisonValue::get(Word), Result.first),
              B.CreateSelect(Invalid, PoisonValue::get(Word), Result.second)};
    }
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor: {
      auto X = Operand(0), Y = Operand(1);
      auto Code = cast<BinaryOperator>(I).getOpcode();
      return {B.CreateBinOp(Code, X.first, Y.first), B.CreateBinOp(Code, X.second, Y.second)};
    }
    case Instruction::Shl: {
      auto X = Operand(0);
      if (auto *Amount = dyn_cast<ConstantInt>(I.getOperand(1))) {
        unsigned N = Amount->getZExtValue();
        if (N >= 32) return {Zero, B.CreateShl(X.first, N - 32)};
        if (!N) return X;
        return {B.CreateShl(X.first, N),
                B.CreateOr(B.CreateShl(X.second, N), B.CreateLShr(X.first, 32 - N))};
      }
      auto N = Operand(1);
      return shiftLeft(B, X, N.first);
    }
    case Instruction::LShr:
    case Instruction::AShr: {
      auto X = Operand(0);
      bool Signed = I.getOpcode() == Instruction::AShr;
      Value *Fill = Signed ? B.CreateSub(Zero, B.CreateLShr(X.second, 31)) : Zero;
      auto HighShift = [&](Value *Amount) {
        // Invert negative words before the logical shift and restore their
        // sign afterwards. No newly emitted signed instruction needs another
        // legalization pass, and every word shift remains below 32.
        return Signed ? B.CreateXor(Fill, B.CreateLShr(B.CreateXor(X.second, Fill), Amount))
                      : B.CreateLShr(X.second, Amount);
      };
      if (auto *Amount = dyn_cast<ConstantInt>(I.getOperand(1))) {
        unsigned N = Amount->getZExtValue();
        if (N >= 32) return {HighShift(B.getInt32(N - 32)), Fill};
        if (!N) return X;
        return {B.CreateOr(B.CreateLShr(X.first, N), B.CreateShl(X.second, 32 - N)),
                HighShift(B.getInt32(N))};
      }
      // The amount is below 64, or the wide shift has no value. From 32 up
      // the high word alone remains. The two left shifts avoid a shift by 32
      // when the amount is zero, where none of the high bits enter the low.
      auto N = Operand(1);
      Value *Within = B.CreateAnd(N.first, 31);
      Value *Upper = B.CreateICmpUGE(N.first, B.getInt32(32));
      Value *High = HighShift(Within);
      Value *Entering = B.CreateShl(B.CreateShl(X.second, 1), B.CreateXor(Within, 31));
      Value *Low = B.CreateOr(B.CreateLShr(X.first, Within), Entering);
      return {B.CreateSelect(Upper, High, Low), B.CreateSelect(Upper, Fill, High)};
    }
    case Instruction::Select: {
      auto X = Operand(1), Y = Operand(2);
      Value *Chosen = I.getOperand(0);
      return {B.CreateSelect(Chosen, X.first, Y.first), B.CreateSelect(Chosen, X.second, Y.second)};
    }
    default:
      llvm_unreachable("the operand graph was checked before materializing words");
    }
  }

  // The low and high words of `V`, built in front of the instruction that
  // defines it: they are available wherever it is.
  static Pair words(Value *V, Pairs &Known, const DataLayout &DL, unsigned &OpenPHIs) {
    if (auto Found = Known.find(V); Found != Known.end())
      return {Found->second.first, Found->second.second};
    IntegerType *Word = Type::getInt32Ty(V->getContext());
    Pair Result;
    if (auto *C = dyn_cast<ConstantInt>(V)) {
      uint64_t Bits = C->getZExtValue();
      Result = {ConstantInt::get(Word, Bits & 0xffffffff), ConstantInt::get(Word, Bits >> 32)};
    } else if (isa<PoisonValue>(V)) {
      Result = {PoisonValue::get(Word), PoisonValue::get(Word)};
    } else if (isa<UndefValue>(V)) {
      Result = {UndefValue::get(Word), UndefValue::get(Word)};
    } else if (auto *Phi = dyn_cast<PHINode>(V)) {
      auto *Low = PHINode::Create(Word, Phi->getNumIncomingValues(), Phi->getName() + ".lo", Phi);
      auto *High = PHINode::Create(Word, Phi->getNumIncomingValues(), Phi->getName() + ".hi", Phi);
      // Remember both PHIs before following the backedges. While either is
      // incomplete, fold constants only: simplification must not infer facts
      // from a PHI that does not yet have all its incoming values.
      Known[V] = {Low, High};
      ++OpenPHIs;
      for (unsigned At = 0; At != Phi->getNumIncomingValues(); ++At) {
        auto Incoming = words(Phi->getIncomingValue(At), Known, DL, OpenPHIs);
        Low->addIncoming(Incoming.first, Phi->getIncomingBlock(At));
        High->addIncoming(Incoming.second, Phi->getIncomingBlock(At));
      }
      --OpenPHIs;
      return {Low, High};
    } else {
      auto *I = cast<Instruction>(V);
      if (OpenPHIs) {
        IRBuilder<> B(I);
        Result = calculate(*I, B, Known, DL, OpenPHIs);
      } else {
        Builder B(I->getContext(), InstSimplifyFolder(DL));
        B.SetInsertPoint(I);
        Result = calculate(*I, B, Known, DL, OpenPHIs);
      }
    }
    Known[V] = {Result.first, Result.second};
    return Result;
  }

  // DCE cannot remove a dead PHI/backedge cycle one instruction at a time.
  // Keep any represented wide value still used outside this set, together
  // with its dependencies; detach the remaining closed graph before erasing.
  static void eraseDead(const Pairs &Known) {
    SmallPtrSet<Instruction *, 32> Candidates, Live;
    SmallVector<Instruction *, 32> Pending;
    for (auto &Entry : Known)
      if (auto *I = dyn_cast<Instruction>(Entry.first)) Candidates.insert(I);
    for (Instruction *I : Candidates)
      for (User *U : I->users())
        if (!Candidates.contains(dyn_cast<Instruction>(U))) {
          if (Live.insert(I).second) Pending.push_back(I);
          break;
        }
    while (!Pending.empty())
      for (Value *Operand : Pending.pop_back_val()->operands())
        if (auto *I = dyn_cast<Instruction>(Operand); Candidates.contains(I) && Live.insert(I).second)
          Pending.push_back(I);
    SmallVector<Instruction *, 32> Dead;
    for (Instruction *I : Candidates)
      if (!Live.contains(I)) Dead.push_back(I);
    for (Instruction *I : Dead) I->dropAllReferences();
    for (Instruction *I : Dead) I->eraseFromParent();
  }

  // The high words decide an ordering unless they are equal; the low words
  // then order as unsigned whatever the comparison's signedness.
  static Value *compare(Builder &B, CmpInst::Predicate P, Pair X, Pair Y) {
    if (P == CmpInst::ICMP_EQ)
      return B.CreateAnd(B.CreateICmpEQ(X.second, Y.second),
                         B.CreateICmpEQ(X.first, Y.first));
    if (P == CmpInst::ICMP_NE)
      return B.CreateOr(B.CreateICmpNE(X.second, Y.second),
                        B.CreateICmpNE(X.first, Y.first));
    Value *High = B.CreateICmp(CmpInst::getStrictPredicate(P), X.second, Y.second);
    Value *Low = B.CreateICmp(ICmpInst::getUnsignedPredicate(P), X.first, Y.first);
    return B.CreateOr(High, B.CreateAnd(B.CreateICmpEQ(X.second, Y.second), Low));
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (has(Native, NativeInt64)) return PreservedAnalyses::all();
    const DataLayout &DL = F.getDataLayout();
    Pairs Known;
    unsigned OpenPHIs = 0;
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Normalized = intrinsicForm(I);
      if (!Normalized) continue;
      Normalized->takeName(&I);
      I.replaceAllUsesWith(Normalized);
      I.eraseFromParent();
      Changed = true;
    }
    ReversePostOrderTraversal<Function *> Blocks(&F);
    for (BasicBlock *Block : Blocks) {
      for (Instruction &I : make_early_inc_range(*Block)) {
        bool Wide = I.getNumOperands() && I.getOperand(0)->getType()->isIntegerTy(64);
        bool Compared = Wide && isa<ICmpInst>(I);
        bool Double = Wide && isa<BitCastInst>(I) && I.getType()->isDoubleTy();
        if (!Compared && !Double && !(Wide && isa<TruncInst>(I) && I.getType()->isIntegerTy(32)))
          continue;
        if (!supported(I.getOperand(0), Known) || (Compared && !supported(I.getOperand(1), Known)))
          continue;
        auto X = words(I.getOperand(0), Known, DL, OpenPHIs);
        Value *Narrow = X.first;
        if (Compared) {
          auto Y = words(I.getOperand(1), Known, DL, OpenPHIs);
          Builder B(I.getContext(), InstSimplifyFolder(DL));
          B.SetInsertPoint(&I);
          Narrow = compare(B, cast<ICmpInst>(I).getPredicate(), X, Y);
        } else if (Double) {
          Builder B(I.getContext(), InstSimplifyFolder(DL));
          B.SetInsertPoint(&I);
          Type *Vector = FixedVectorType::get(B.getInt32Ty(), 2);
          Value *Bits = B.CreateInsertElement(PoisonValue::get(Vector), X.first, B.getInt32(0));
          Bits = B.CreateInsertElement(Bits, X.second, B.getInt32(1));
          Narrow = B.CreateBitCast(Bits, I.getType());
        }
        // Folding may hand back a word that already has a name, or a constant.
        if (isa<Instruction>(Narrow) && !Narrow->hasName()) Narrow->takeName(&I);
        I.replaceAllUsesWith(Narrow);
        I.eraseFromParent();
        Changed = true;
      }
    }
    eraseDead(Known);
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Normalized unsigned long division. One loop step sets one quotient bit;
// aligning the divisor's leading bit bounds the loop to 1..64 iterations.
// No caller CFG changes until word PHIs and dead wide cycles are complete.
struct WordDivisions : PassInfoMixin<WordDivisions> {
  static void define(Function &F) {
    using Pair = WordPairs::Pair;
    auto &C = F.getContext();
    IRBuilder<> B(C);
    Type *Word = B.getInt32Ty();
    Value *Zero = B.getInt32(0);
    Pair N{F.getArg(0), F.getArg(1)}, D{F.getArg(2), F.getArg(3)};
    auto Block = [&](StringRef Name) { return BasicBlock::Create(C, Name, &F); };
    auto *Entry = Block("entry"), *Invalid = Block("invalid"), *Bounds = Block("bounds");
    auto *Small = Block("small"), *UnitCheck = Block("unit.check"), *Unit = Block("unit");
    auto *NarrowCheck = Block("narrow.check"), *Narrow = Block("narrow");
    auto *Setup = Block("setup"), *Loop = Block("divide"), *Latch = Block("latch"), *Done = Block("done");
    auto Return = [&](Pair Q, Pair R) {
      Value *Result = PoisonValue::get(F.getReturnType());
      unsigned At = 0;
      for (Value *V : {Q.first, Q.second, R.first, R.second})
        Result = B.CreateInsertElement(Result, V, B.getInt32(At++));
      B.CreateRet(Result);
    };
    auto Below = [&](Pair X, Pair Y) {
      return B.CreateOr(B.CreateICmpULT(X.second, Y.second),
                        B.CreateAnd(B.CreateICmpEQ(X.second, Y.second),
                                    B.CreateICmpULT(X.first, Y.first)));
    };
    B.SetInsertPoint(Entry);
    // The source arithmetic may propagate a poison dividend into a later
    // freeze. Branching on that poison would introduce immediate undefined
    // behavior. Choose stable words before using either operand in control
    // flow; defined input words are unchanged.
    N = {B.CreateFreeze(N.first), B.CreateFreeze(N.second)};
    D = {B.CreateFreeze(D.first), B.CreateFreeze(D.second)};
    B.CreateCondBr(B.CreateICmpEQ(B.CreateOr(D.first, D.second), Zero), Invalid, Bounds);
    B.SetInsertPoint(Invalid);
    B.CreateRet(PoisonValue::get(F.getReturnType()));
    B.SetInsertPoint(Bounds);
    B.CreateCondBr(Below(N, D), Small, UnitCheck);
    B.SetInsertPoint(Small);
    Return({Zero, Zero}, N);
    B.SetInsertPoint(UnitCheck);
    B.CreateCondBr(B.CreateAnd(B.CreateICmpEQ(D.first, B.getInt32(1)),
                              B.CreateICmpEQ(D.second, Zero)), Unit, NarrowCheck);
    B.SetInsertPoint(Unit);
    Return(N, {Zero, Zero});
    B.SetInsertPoint(NarrowCheck);
    B.CreateCondBr(B.CreateICmpEQ(B.CreateOr(N.second, D.second), Zero), Narrow, Setup);
    B.SetInsertPoint(Narrow);
    Return({B.CreateUDiv(N.first, D.first), Zero}, {B.CreateURem(N.first, D.first), Zero});
    B.SetInsertPoint(Setup);
    auto Leading = [&](Pair X) {
      auto Scan = [&](Value *V) {
        return B.CreateIntrinsic(Intrinsic::ctlz, {Word}, {V, B.getFalse()});
      };
      return B.CreateSelect(B.CreateICmpEQ(X.second, Zero),
                            B.CreateAdd(B.getInt32(32), Scan(X.first)), Scan(X.second));
    };
    Value *Distance = B.CreateSub(Leading(D), Leading(N));
    Pair Divisor = WordPairs::shiftLeft(B, D, Distance);
    Pair Bit = WordPairs::shiftLeft(B, {B.getInt32(1), Zero}, Distance);
    B.CreateBr(Loop);
    B.SetInsertPoint(Loop);
    auto Phi = [&](Value *Initial, StringRef Name) {
      auto *P = B.CreatePHI(Word, 2, Name);
      P->addIncoming(Initial, Setup);
      return P;
    };
    auto *DLow = Phi(Divisor.first, "divisor.lo"), *DHigh = Phi(Divisor.second, "divisor.hi");
    auto *BLow = Phi(Bit.first, "bit.lo"), *BHigh = Phi(Bit.second, "bit.hi");
    auto *RLow = Phi(N.first, "remainder.lo"), *RHigh = Phi(N.second, "remainder.hi");
    auto *QLow = Phi(Zero, "quotient.lo"), *QHigh = Phi(Zero, "quotient.hi");
    auto *Left = Phi(Distance, "remaining");
    Value *Take = B.CreateNot(Below({RLow, RHigh}, {DLow, DHigh}));
    Value *Borrow = B.CreateZExt(B.CreateICmpULT(RLow, DLow), Word);
    Pair R{B.CreateSelect(Take, B.CreateSub(RLow, DLow), RLow),
           B.CreateSelect(Take, B.CreateSub(B.CreateSub(RHigh, DHigh), Borrow), RHigh)};
    Pair Q{B.CreateOr(QLow, B.CreateSelect(Take, BLow, Zero)),
           B.CreateOr(QHigh, B.CreateSelect(Take, BHigh, Zero))};
    B.CreateCondBr(B.CreateICmpEQ(Left, Zero), Done, Latch);
    B.SetInsertPoint(Latch);
    auto Right = [&](Value *Low, Value *High) -> Pair {
      return {B.CreateOr(B.CreateLShr(Low, 1), B.CreateShl(High, 31)), B.CreateLShr(High, 1)};
    };
    Pair NextD = Right(DLow, DHigh), NextB = Right(BLow, BHigh);
    DLow->addIncoming(NextD.first, Latch); DHigh->addIncoming(NextD.second, Latch);
    BLow->addIncoming(NextB.first, Latch); BHigh->addIncoming(NextB.second, Latch);
    RLow->addIncoming(R.first, Latch); RHigh->addIncoming(R.second, Latch);
    QLow->addIncoming(Q.first, Latch); QHigh->addIncoming(Q.second, Latch);
    Left->addIncoming(B.CreateSub(Left, B.getInt32(1)), Latch);
    B.CreateBr(Loop);
    B.SetInsertPoint(Done);
    Return(Q, R);
    F.setLinkage(GlobalValue::InternalLinkage);
    F.addFnAttr(Attribute::AlwaysInline);
  }

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    // Snapshot declarations: defining a helper adds intrinsic declarations.
    SmallVector<Function *, 4> Pending;
    for (Function &F : M)
      if (F.hasFnAttribute(WordDivisionTag) && F.isDeclaration() && !F.use_empty())
        Pending.push_back(&F);
    for (Function *F : Pending) {
      define(*F);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Whether the table stage reads a value of this type from a constant's words:
// an integer of one, two, four or eight bytes, or an F32/F64.
bool isTableValue(Type *Ty) {
  return Ty->isFloatTy() || Ty->isDoubleTy() || Ty->isIntegerTy(8) || Ty->isIntegerTy(16) ||
         Ty->isIntegerTy(32) || Ty->isIntegerTy(64);
}

// The low bits that are zero in every value of an offset's term: those of its
// scale, and those its index is known to keep, as one shifted into place
// before it is added.
unsigned termZeros(const Value *Variable, const APInt &Scale, const DataLayout &DL) {
  return Scale.countr_zero() + computeKnownBits(Variable, DL).countMinTrailingZeros();
}

// Collects the loads that read a constant through Address, whose offset in the
// constant is a multiple of `1 << Zeros`, two at most, whatever its indices
// are. False when the constant has another use, or one the table stage cannot
// take from the constant's words: a load that is not a simple one of a table
// value, an offset that is not a multiple of the value's size, or of four for
// a wider one, or an address that is not in bounds.
bool tableLoads(Value *Address, unsigned Zeros, const DataLayout &DL,
                SmallVectorImpl<LoadInst *> &Loads) {
  for (User *U : Address->users()) {
    if (auto *GEP = dyn_cast<GEPOperator>(U)) {
      SmallMapVector<Value *, APInt, 4> Variables;
      APInt Constant(32, 0);
      if (!GEP->isInBounds() || !GEP->collectOffset(DL, 32, Variables, Constant))
        return false;
      unsigned Kept = std::min(Zeros, Constant.countr_zero());
      for (const auto &Scaled : Variables)
        Kept = std::min(Kept, termZeros(Scaled.first, Scaled.second, DL));
      if (!tableLoads(GEP, Kept, DL, Loads)) return false;
    } else if (auto *L = dyn_cast<LoadInst>(U);
               L && L->isSimple() && isTableValue(L->getType()) &&
               (uint64_t(1) << Zeros) >=
                   std::min<uint64_t>(DL.getTypeStoreSize(L->getType()).getFixedValue(), 4)) {
      Loads.push_back(L);
    } else {
      return false;
    }
  }
  return true;
}

// The one form constant data reaches the encoder in: a load of one U32 word
// of a constant array of them.
bool isTableWord(const LoadInst &L) {
  auto *GEP = dyn_cast<GetElementPtrInst>(L.getPointerOperand());
  if (!GEP || !L.getType()->isIntegerTy(32) || GEP->getNumIndices() != 2) return false;
  auto *G = dyn_cast<GlobalVariable>(GEP->getPointerOperand());
  auto *Words = dyn_cast<ArrayType>(GEP->getSourceElementType());
  auto *First = dyn_cast<ConstantInt>(GEP->getOperand(1));
  return G && G->isConstant() && Words && Words == G->getValueType() &&
         Words->getElementType()->isIntegerTy(32) && First && First->isZero();
}

// A constant the donor reads by index: a Rust `const` array or `static`, or
// the table LLVM makes of a `match`. Rust writes such data as bytes and
// addresses it by byte offset, a pointer cast LLVM 23's shader encoder crashes
// on. This stage gives each constant whose every use is a load of a table
// value a copy typed as U32 words, and each load its value from the words its
// offset names. An F32 takes a word's bits, as a storage word does. A one- or
// two-byte integer, which LLVM also makes of a wider read whose other bits go
// unused, is its bits of the word that holds it. A 64-bit integer joins two
// words, in the form the word-pair stage takes apart for a record without
// 64-bit integers. F64 bitcasts two U32 lanes without native Int64. The offsets
// are the donor's, so their bounds stay its
// obligation. The encoder keeps the copy as a variable, with that
// initializer, of each function that reads it. A constant read any other way,
// one whose size is not a multiple of four bytes and one whose initializer
// does not fold to words keep their form for Verify to refuse. It runs after
// the last InstCombine, which would fold a word's address back into a byte
// offset.
struct ConstantTables : PassInfoMixin<ConstantTables> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    Type *Word = Type::getInt32Ty(M.getContext());
    SmallVector<GlobalVariable *, 4> Constants;
    for (GlobalVariable &G : M.globals())
      if (G.isConstant() && G.hasDefinitiveInitializer() && G.hasLocalLinkage() &&
          G.getAddressSpace() == 0)
        Constants.push_back(&G);
    bool Changed = false;
    for (GlobalVariable *G : Constants) {
      G->removeDeadConstantUsers();
      uint64_t Bytes = DL.getTypeAllocSize(G->getValueType()).getFixedValue();
      SmallVector<LoadInst *, 8> Loads;
      if (Bytes % 4 || !tableLoads(G, 2, DL, Loads) || Loads.empty()) continue;
      SmallVector<uint32_t, 16> Values;
      for (uint64_t At = 0; At < Bytes; At += 4)
        if (auto *Value = dyn_cast_or_null<ConstantInt>(ConstantFoldLoadFromConst(
                G->getInitializer(), Word, APInt(32, At), DL)))
          Values.push_back(uint32_t(Value->getZExtValue()));
      if (Values.size() != Bytes / 4) continue;
      auto *Table = new GlobalVariable(
          M, ArrayType::get(Word, Values.size()), true, GlobalValue::PrivateLinkage,
          ConstantDataArray::get(M.getContext(), ArrayRef<uint32_t>(Values)),
          G->getName() + ".words");
      Table->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
      Table->setAlignment(Align(4));
      for (LoadInst *L : Loads) {
        IRBuilder<InstSimplifyFolder> B(M.getContext(), InstSimplifyFolder(DL));
        B.SetInsertPoint(L);
        Type *Ty = L->getType();
        // A value of four bytes or more starts on a word, whose index each
        // term of its offset divides into exactly: the scale does, or the
        // product where the index holds the multiple. A narrower one keeps
        // its offset in bytes.
        unsigned Words = DL.getTypeStoreSize(Ty).getFixedValue() >= 4 ? 2 : 0;
        Value *At = B.getInt32(0);
        for (GEPOperator *GEP : origin(L->getPointerOperand(), false).Geps) {
          SmallMapVector<Value *, APInt, 4> Variables;
          APInt Constant(32, 0);
          GEP->collectOffset(DL, 32, Variables, Constant);
          At = B.CreateAdd(At, ConstantInt::get(Word, Constant.ashr(Words)));
          for (auto &[Variable, Scale] : Variables) {
            Value *Index = B.CreateSExtOrTrunc(Variable, Word);
            At = B.CreateAdd(
                At, Scale.countr_zero() >= Words
                        ? B.CreateMul(Index, ConstantInt::get(Word, Scale.ashr(Words)))
                        : B.CreateAShr(B.CreateMul(Index, ConstantInt::get(Word, Scale)), Words));
          }
        }
        // An instruction, so that the address is not folded into a constant
        // expression of another shape.
        auto Loaded = [&](Value *Index) {
          auto *Address = GetElementPtrInst::CreateInBounds(
              Table->getValueType(), Table, {B.getInt32(0), Index}, "clumsy.table", L->getIterator());
          return new LoadInst(Word, Address, "", false, Align(4), L->getIterator());
        };
        Value *Read;
        if (Ty->isDoubleTy()) {
          Value *Bits = PoisonValue::get(FixedVectorType::get(Word, 2));
          Bits = B.CreateInsertElement(Bits, Loaded(At), uint64_t(0));
          Bits = B.CreateInsertElement(Bits, Loaded(B.CreateAdd(At, B.getInt32(1))), 1);
          Read = B.CreateBitCast(Bits, Ty);
        } else if (Ty->isIntegerTy(64)) {
          Value *Low = B.CreateZExt(Loaded(At), Ty);
          Value *High = B.CreateZExt(Loaded(B.CreateAdd(At, B.getInt32(1))), Ty);
          Read = B.CreateOr(Low, B.CreateShl(High, 32));
        } else if (Words)
          Read = B.CreateBitCast(Loaded(At), Ty);
        else
          Read = B.CreateTrunc(
              B.CreateLShr(Loaded(B.CreateLShr(At, 2)), B.CreateShl(B.CreateAnd(At, 3), 3)), Ty);
        Read->takeName(L);
        L->replaceAllUsesWith(Read);
        L->eraseFromParent();
      }
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Expands the access stage's atomic calls into the instructions they name. It
// runs after the last InstCombine for the same reason the workgroup stage
// does: a workgroup word address has to stay an access chain.
struct Atomics : PassInfoMixin<Atomics> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    static constexpr AtomicRMWInst::BinOp Operations[] = {
        AtomicRMWInst::Xchg, AtomicRMWInst::Add, AtomicRMWInst::Sub,
        AtomicRMWInst::And,  AtomicRMWInst::Or,  AtomicRMWInst::Xor,
        AtomicRMWInst::Max,  AtomicRMWInst::Min, AtomicRMWInst::UMax,
        AtomicRMWInst::UMin};
    static constexpr AtomicOrdering Orderings[] = {
        AtomicOrdering::Monotonic, AtomicOrdering::Acquire,
        AtomicOrdering::Release, AtomicOrdering::AcquireRelease};
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      bool Shared = false;
      auto Form = atomicForm(I, "_storage");
      if (!Form) {
        Form = atomicForm(I, "_workgroup");
        Shared = true;
      }
      if (!Form) continue;
      auto *Call = cast<CallInst>(&I);
      unsigned Count = *Form == AtomicForm::Load ? 4 : *Form == AtomicForm::Store ? 5 : 6;
      if (Call->arg_size() != Count)
        fail(I, "invalid atomic marker signature");
      auto Code = [&](unsigned Index) {
        auto *C = dyn_cast<ConstantInt>(Call->getArgOperand(Index));
        if (!C)
          fail(I, "atomic operation, ordering and scope must be constant after inlining");
        return C->getZExtValue();
      };
      uint64_t Order = Code(Count - 2), Scope = Code(Count - 1);
      // Vulkan's memory model stops at acquire-release, and LLVM admits no
      // release on a load or acquire on a store.
      bool Ordered = Order < std::size(Orderings);
      if (*Form == AtomicForm::Load)
        Ordered &= Orderings[Ordered ? Order : 0] != AtomicOrdering::Release &&
                   Orderings[Ordered ? Order : 0] != AtomicOrdering::AcquireRelease;
      if (*Form == AtomicForm::Store)
        Ordered &= Orderings[Ordered ? Order : 0] != AtomicOrdering::Acquire &&
                   Orderings[Ordered ? Order : 0] != AtomicOrdering::AcquireRelease;
      if (!Ordered)
        fail(I, "atomic ordering has no shader form for this operation");
      if (Scope != AtomicScopeBlock && Scope != AtomicScopeDevice)
        fail(I, "atomic scope has no shader form; use the block or the device");
      SyncScope::ID Sync = F.getContext().getOrInsertSyncScopeID(
          Scope == AtomicScopeBlock ? "workgroup" : "device");
      IRBuilder<InstSimplifyFolder> B(F.getContext(),
                                    InstSimplifyFolder(F.getDataLayout()));
      B.SetInsertPoint(&I);
      Value *Word = Call->getArgOperand(1);
      Value *Pointer;
      if (Shared) {
        auto *Storage = dyn_cast<GlobalVariable>(Call->getArgOperand(0));
        if (!Storage || !isWorkgroupStorage(*Storage))
          fail(I, "atomic workgroup word lost its shared-memory declaration");
        // Built without folding, like every workgroup access chain.
        Pointer = GetElementPtrInst::Create(
            Storage->getValueType(), Storage, {B.getInt32(0), Word},
            "clumsy.shared", I.getIterator());
      } else {
        auto *Resource = dyn_cast<IntrinsicInst>(Call->getArgOperand(0));
        if (!Resource ||
            Resource->getIntrinsicID() != Intrinsic::spv_resource_getpointer)
          fail(I, "atomic storage word lost its resource root");
        Pointer = B.CreateCall(
            Resource->getCalledFunction(),
            {Resource->getArgOperand(0), Word},
            "clumsy.address");
      }
      Value *Result = nullptr;
      if (*Form == AtomicForm::Load) {
        auto *Load = B.CreateAlignedLoad(B.getInt32Ty(), Pointer, Align(4));
        Load->setAtomic(Orderings[Order], Sync);
        Result = Load;
      } else if (*Form == AtomicForm::Store) {
        auto *Store = B.CreateAlignedStore(Call->getArgOperand(2), Pointer, Align(4));
        Store->setAtomic(Orderings[Order], Sync);
      } else {
        uint64_t Operation = Code(2);
        // Native signed min/max take their meaning from the opcode. The
        // optional WGSL boundary rejects them if Naga would change it.
        if (Operation >= std::size(Operations))
          fail(I, "atomic operation has no shader form on U32 words");
        Result = B.CreateAtomicRMW(Operations[Operation], Pointer,
                                   Call->getArgOperand(3), Align(4),
                                   Orderings[Order], Sync);
      }
      if (Result) Call->replaceAllUsesWith(Result);
      Call->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// SPIR-V execution modes for one float width, as LLVM's shader backend reads
// them from `!spirv.ExecutionMode`.
constexpr unsigned DenormPreserve = 4459;
constexpr unsigned SignedZeroInfNanPreserve = 4461;
constexpr unsigned RoundingModeRTE = 4462;

// Vulkan defines a `half` only as far as the entry asks: by default a device
// may flush denormals, drop the sign of zero, NaNs and infinities, and round
// a narrowing toward zero. A module that holds `half` values declares that
// 16-bit floats keep all of them and round to nearest, ties to even, which
// is what the codec of the portable record does. A device that cannot honor
// a mode reports so, and takes the entry's next record.
//
// A record built for native capabilities also declares that its 32-bit
// floats keep the sign of zero, NaNs and infinities, where the module
// computes in them: without the mode a driver may answer a NaN input with
// any value. The portable record declares nothing, so it runs everywhere.
//
// Native double also keeps the sign of zero, NaNs and infinities, and rounds
// to nearest, ties to even. Its denormals follow the shader environment: no
// 64-bit denormal mode is requested. Full binary16 FMA widens its operands
// to double; its smallest nonzero product quantum is 2^-48, far above the
// double subnormal range, so those intermediates need no denormal mode.
struct FloatControls : PassInfoMixin<FloatControls> {
  uint32_t Native;
  explicit FloatControls(uint32_t Native) : Native(Native) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    Function *Main = M.getFunction("main");
    if (!Main) return PreservedAnalyses::all();
    // Cooperative matrices require Logical Vulkan, not the shader backend's
    // default GLSL450. Select it only when this entry actually uses the leaf.
    bool Matrix = M.getFunction("__clumsy_matrix_multiply_add") != nullptr;
    if (Matrix) {
      IRBuilder<> B(M.getContext());
      M.getOrInsertNamedMetadata("spirv.MemoryModel")->addOperand(MDNode::get(
          M.getContext(), {ConstantAsMetadata::get(B.getInt32(0)),
                           ConstantAsMetadata::get(B.getInt32(3))}));
    }
    auto IsHalf = [](const Value *V) { return V->getType()->isHalfTy(); };
    auto IsFloat = [](const Value *V) { return V->getType()->isFloatTy(); };
    auto IsDouble = [](const Value *V) { return V->getType()->isDoubleTy(); };
    bool Half = false, Float = false, Double = false;
    for (Function &F : M)
      for (Instruction &I : instructions(F)) {
        // The +0 seed is a constituent of OpCompositeConstruct, not scalar
        // F32 arithmetic. Do not narrow matrix admission for that literal.
        if (calls(I, "__clumsy_matrix_splat")) continue;
        Half |= IsHalf(&I) || any_of(I.operand_values(), IsHalf);
        Float |= IsFloat(&I) || any_of(I.operand_values(), IsFloat);
        Double |= IsDouble(&I) || any_of(I.operand_values(), IsDouble);
      }
    Float &= Native != 0;
    Double &= has(Native, NativeFloat64);
    if (!Half && !Float && !Double)
      return Matrix ? PreservedAnalyses::none() : PreservedAnalyses::all();
    LLVMContext &C = M.getContext();
    NamedMDNode *Modes = M.getOrInsertNamedMetadata("spirv.ExecutionMode");
    auto Declare = [&](unsigned Mode, unsigned Width) {
      auto Word = [&](unsigned Value) {
        return ConstantAsMetadata::get(ConstantInt::get(Type::getInt32Ty(C), Value));
      };
      Modes->addOperand(MDNode::get(
          C, {ValueAsMetadata::get(Main), Word(Mode), Word(Width)}));
    };
    if (Half)
      for (unsigned Mode : {DenormPreserve, SignedZeroInfNanPreserve, RoundingModeRTE})
        Declare(Mode, 16);
    if (Float) Declare(SignedZeroInfNanPreserve, 32);
    if (Double)
      for (unsigned Mode : {SignedZeroInfNanPreserve, RoundingModeRTE})
        Declare(Mode, 64);
    return PreservedAnalyses::all();
  }
};

// Whether a record lowered for `Native` may hold a value of this type.
bool recordType(Type *Ty, uint32_t Native) {
  if (Ty->isVoidTy() || Ty->isMetadataTy() || Ty->isTokenTy() ||
      Ty->isIntegerTy(1) || Ty->isIntegerTy(32) || Ty->isFloatTy()) return true;
  if (Ty->isHalfTy()) return has(Native, NativeFloat16);
  if (Ty->isDoubleTy()) return has(Native, NativeFloat64);
  if (Ty->isIntegerTy(64)) return has(Native, NativeInt64);
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() == 0 ||
           Ty->getPointerAddressSpace() == StorageAddressSpace ||
           Ty->getPointerAddressSpace() == WorkgroupAddressSpace;
  if (auto *Ext = dyn_cast<TargetExtType>(Ty))
    return isBufferType(Ty) ||
           (has(Native, NativeSubgroup) && Ext->getName() == "spirv.CooperativeMatrixKHR");
  if (Ty->isIntegerTy() || Ty->isFloatingPointTy()) return false;
  if (auto *V = dyn_cast<VectorType>(Ty); V && V->getElementCount().isScalable())
    return false;
  for (Type *Element : Ty->subtypes())
    if (!recordType(Element, Native)) return false;
  return true;
}

// Donor arrays can remain byte-typed even when their actual fields are words.
// A dynamic constructor index prevents SROA from removing that storage. Keep
// the original byte displacement, but give each independently writable unit
// its own U32 cell. The unit is the common alignment/extent of every access,
// capped at four bytes. A byte write must never read an uninitialized neighbor
// through a packed read/modify/write. Wider values are assembled only when the
// original program reads them; arithmetic legalization remains a later stage.
struct PrivateStorage : PassInfoMixin<PrivateStorage> {
  static bool valueType(Type *Ty) {
    if (Ty->isFloatTy() || Ty->isHalfTy() || Ty->isDoubleTy()) return true;
    auto *Integer = dyn_cast<IntegerType>(Ty);
    return Integer && Integer->getBitWidth() >= 8 &&
           Integer->getBitWidth() <= 128 && Integer->getBitWidth() % 8 == 0;
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    SmallVector<AllocaInst *, 16> Allocations;
    for (Instruction &I : instructions(F))
      if (auto *A = dyn_cast<AllocaInst>(&I);
          A && A->isStaticAlloca() && !A->isArrayAllocation() &&
          A->getAddressSpace() == 0 && !containsPointer(A->getAllocatedType()))
        Allocations.push_back(A);
    bool Changed = false;
    for (AllocaInst *A : Allocations) {
      TypeSize Extent = DL.getTypeAllocSize(A->getAllocatedType());
      if (Extent.isScalable() || !Extent.getFixedValue() ||
          Extent.getFixedValue() >= (uint64_t(1) << 32)) continue;
      unsigned Unit = std::min<uint64_t>(4, A->getAlign().value());
      SmallVector<Value *, 16> Pending{A};
      SmallPtrSet<Value *, 32> Seen;
      SmallVector<Instruction *, 16> Pointers, Lifetimes, Accesses;
      bool Supported = true, Needed = !recordType(A->getAllocatedType(), 0);
      // Validate the complete use graph before changing any address. Escapes,
      // pointer choices, volatile/atomic accesses and surviving copies keep
      // their original graph for the final verifier to diagnose.
      while (!Pending.empty() && Supported) {
        Value *Pointer = Pending.pop_back_val();
        if (!Seen.insert(Pointer).second) continue;
        for (User *U : Pointer->users()) {
          if (auto *G = dyn_cast<GetElementPtrInst>(U)) {
            SmallMapVector<Value *, APInt, 4> Variables;
            APInt Constant(32, 0);
            if (G->getPointerOperand() != Pointer ||
                !G->collectOffset(DL, 32, Variables, Constant)) {
              Supported = false;
              break;
            }
            Pointers.push_back(G);
            Pending.push_back(G);
            continue;
          }
          if (auto *Cast = dyn_cast<BitCastInst>(U); Cast && Cast->getType()->isPointerTy()) {
            Pointers.push_back(Cast);
            Pending.push_back(Cast);
            continue;
          }
          if (auto *Lifetime = dyn_cast<IntrinsicInst>(U);
              Lifetime && (Lifetime->getIntrinsicID() == Intrinsic::lifetime_start ||
                           Lifetime->getIntrinsicID() == Intrinsic::lifetime_end)) {
            Lifetimes.push_back(Lifetime);
            continue;
          }
          Type *Ty = nullptr;
          Align Alignment(1);
          if (auto *Load = dyn_cast<LoadInst>(U);
              Load && Load->isSimple() && Load->getPointerOperand() == Pointer) {
            Ty = Load->getType();
            Alignment = Load->getAlign();
          } else if (auto *Store = dyn_cast<StoreInst>(U);
                     Store && Store->isSimple() && Store->getPointerOperand() == Pointer) {
            Ty = Store->getValueOperand()->getType();
            Alignment = Store->getAlign();
          }
          if (!Ty || !valueType(Ty)) {
            Supported = false;
            break;
          }
          Needed |= !recordType(Ty, 0);
          Unit = std::min<uint64_t>(Unit, Alignment.value());
          Unit = commonAlignment(Align(Unit), DL.getTypeStoreSize(Ty).getFixedValue()).value();
          Accesses.push_back(cast<Instruction>(U));
        }
      }
      if (!Supported || !Needed || Accesses.empty()) continue;
      uint64_t CellCount = divideCeil(Extent.getFixedValue(), Unit);
      // Cell addressing still uses the donor's 32-bit pointer/index domain.
      if (CellCount >= (uint64_t(1) << 30)) continue;
      IRBuilder<InstSimplifyFolder> B(A->getContext(), InstSimplifyFolder(DL));
      B.SetInsertPoint(A);
      auto *Cells = ArrayType::get(B.getInt32Ty(), CellCount);
      auto *Storage = B.CreateAlloca(Cells, nullptr, A->getName() + ".words");
      Storage->setAlignment(Align(4));
      for (Instruction *I : Accesses) {
        auto *Load = dyn_cast<LoadInst>(I);
        auto *Store = dyn_cast<StoreInst>(I);
        Value *Pointer = Load ? Load->getPointerOperand() : Store->getPointerOperand();
        Type *Ty = Load ? Load->getType() : Store->getValueOperand()->getType();
        unsigned Bits = DL.getTypeSizeInBits(Ty).getFixedValue();
        auto *Integer = B.getIntNTy(Bits);
        B.SetInsertPoint(I);
        B.SetCurrentDebugLocation(I->getDebugLoc());
        Value *Index = B.CreateLShr(displacement(origin(Pointer, false), B, DL, *I),
                                   Log2_32(Unit));
        Value *ValueBits = Load ? B.getIntN(Bits, 0) :
            Ty->isIntegerTy() ? Store->getValueOperand() :
            B.CreateBitCast(Store->getValueOperand(), Integer);
        for (unsigned Part = 0; Part != Bits / (Unit * 8); ++Part) {
          Value *Cell = B.CreateInBoundsGEP(Cells, Storage,
              {B.getInt32(0), B.CreateAdd(Index, B.getInt32(Part))});
          unsigned Shift = Part * Unit * 8;
          if (Load) {
            Value *Word = B.CreateAlignedLoad(B.getInt32Ty(), Cell, Align(4));
            if (Unit < 4) Word = B.CreateAnd(Word, B.getInt32((1u << (Unit * 8)) - 1));
            Value *Piece = B.CreateZExtOrTrunc(Word, Integer);
            if (Shift) Piece = B.CreateShl(Piece, Shift);
            ValueBits = B.CreateOr(ValueBits, Piece);
          } else {
            Value *Piece = Shift ? B.CreateLShr(ValueBits, Shift) : ValueBits;
            Piece = B.CreateZExtOrTrunc(Piece, B.getInt32Ty());
            if (Unit < 4) Piece = B.CreateAnd(Piece, B.getInt32((1u << (Unit * 8)) - 1));
            B.CreateAlignedStore(Piece, Cell, Align(4));
          }
        }
        if (Load) Load->replaceAllUsesWith(Ty->isIntegerTy() ? ValueBits : B.CreateBitCast(ValueBits, Ty));
        I->eraseFromParent();
      }
      // Lifetime markers are optimization hints. Removing them does not
      // initialize a cell or join the lifetimes of separately allocated objects.
      for (Instruction *I : Lifetimes) I->eraseFromParent();
      // A GEP can have several users, so erase only after its children are gone.
      while (!Pointers.empty()) {
        auto End = llvm::remove_if(Pointers, [](Instruction *I) {
          if (!I->use_empty()) return false;
          I->eraseFromParent();
          return true;
        });
        Pointers.erase(End, Pointers.end());
      }
      A->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Whether a record lowered for `Native` holds this sixteen-bit integer as the
// bits of a `half`.
bool isHalfBits(const Instruction &I, uint32_t Native) {
  return has(Native, NativeFloat16) && isHalfBitsShape(I);
}

struct Verify : PassInfoMixin<Verify> {
  uint32_t Native;
  explicit Verify(uint32_t Native) : Native(Native) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    checkLayout(M);
    auto &FAM = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    // Check the representation here. The provider checks storage capacity
    // against each emitted record, including software subgroup scratch.
    for (GlobalVariable &G : M.globals()) {
      if (G.getAddressSpace() != WorkgroupAddressSpace) continue;
      if (!isWorkgroupStorage(G))
        reportFatalUsageError("Clumsy SPIR-V: workgroup variable is not U32 words: " +
                              G.getName());
      // An address held by a constant has left the access chains checked
      // below: a generic-space cast or an integer conversion of the variable.
      for (const User *U : G.users())
        if (auto *C = dyn_cast<Constant>(U);
            C && (isa<GlobalValue>(C) || C->isConstantUsed()))
          reportFatalUsageError("Clumsy SPIR-V: the address of workgroup variable " +
                                G.getName() + " is used outside a U32 word access");
    }
    for (Function &F : M) {
      if (F.isDeclaration()) continue;
      if (containsPointer(F.getReturnType()))
        reportFatalUsageError("Clumsy SPIR-V: pointer-returning function survived inlining: " +
                              F.getName());
      for (Argument &A : F.args())
        if (containsPointer(A.getType()) || !recordType(A.getType(), Native))
          reportFatalUsageError("Clumsy SPIR-V: unsupported function parameter survived inlining: " +
                                F.getName());
      // LLVM 23's shader structurizer can discard a conditional header edge in
      // a no-exit loop, then leave poison stores after its internal mem2reg.
      // The entry's checked dispatch bounds remove zero-stride artifacts;
      // diagnose any genuine remaining loop before reaching that backend path.
      auto &LI = FAM.getResult<LoopAnalysis>(F);
      for (Loop *L : LI.getLoopsInPreorder()) {
        SmallVector<BasicBlock *, 4> Exits;
        L->getExitBlocks(Exits);
        if (Exits.empty())
          fail(*L->getHeader()->getTerminator(),
               "loop without a structural exit is unsupported by LLVM 23 "
               "shader structurization");
      }
      for (Instruction &I : instructions(F)) {
        // StructurizeCFG needs lower-switch first: missing switch predicates
        // can otherwise become direct undef conditions and silently drop work.
        // Check only direct conditions, not undef on inactive PHI edges.
        Value *Condition = nullptr;
        if (auto *Branch = dyn_cast<CondBrInst>(&I))
          Condition = Branch->getCondition();
        else if (auto *Switch = dyn_cast<SwitchInst>(&I))
          Condition = Switch->getCondition();
        // PoisonValue derives from UndefValue in LLVM's constant hierarchy.
        if (Condition && isa<UndefValue>(Condition))
          fail(I, "undef or poison control-flow condition survived lowering; "
                  "run lower-switch before structurizecfg");
        if (isa<AddrSpaceCastInst, PtrToIntInst, IntToPtrInst>(&I))
          fail(I, "unresolved pointer conversion; preserve resource provenance and "
                  "eliminate donor pointer-containing objects before shader codegen");
        // Asked before the value's width, so a table the stage left alone
        // is refused as the table it is and not as the narrow value it holds.
        if (auto *L = dyn_cast<LoadInst>(&I);
            L && isa<GlobalVariable>(origin(L->getPointerOperand(), false).Root) &&
            L->getPointerAddressSpace() == 0 && !isTableWord(*L))
          fail(I, "constant data is read other than as an 8-, 16-, 32- or 64-bit "
                  "integer or an F32/F64 at an in-bounds offset that is a multiple of "
                  "its size, or of four for a 64-bit one, in a constant of whole "
                  "words; clumsy-spirv-constant-tables types only those reads");
        if (!recordType(I.getType(), Native) && !isHalfBits(I, Native))
          fail(I, "live narrow or wide arithmetic requires explicit lowering; "
                  "the portable profile uses U32/F32 computation");
        if (auto *A = dyn_cast<AllocaInst>(&I)) {
          if (!A->isStaticAlloca())
            fail(I, "dynamic local storage is unsupported in the portable shader profile");
          if (containsPointer(A->getAllocatedType()))
            fail(I, "pointer-containing local survived argument scalar replacement");
          if (!recordType(A->getAllocatedType(), Native))
            fail(I, "local byte assembly or unsupported value width survived scalar replacement");
        }
        if ((isa<PHINode, SelectInst>(&I)) && I.getType()->isPointerTy())
          fail(I, "pointer selection requires resource specialization before shader codegen");
        if (auto *L = dyn_cast<LoadInst>(&I); L && containsPointer(L->getType()))
          fail(I, "stored pointer survived argument scalar replacement");
        if (auto *S = dyn_cast<StoreInst>(&I); S && containsPointer(S->getValueOperand()->getType()))
          fail(I, "pointer store survived argument scalar replacement");
        // Storage reaches the encoder only as U32 words.
        if (auto *L = dyn_cast<LoadInst>(&I);
            L && L->getPointerAddressSpace() == StorageAddressSpace &&
            !L->getType()->isIntegerTy(32))
          fail(I, "storage load is not a U32 word; run clumsy-spirv-storage-words "
                  "after the last InstCombine");
        if (auto *S = dyn_cast<StoreInst>(&I);
            S && S->getPointerAddressSpace() == StorageAddressSpace &&
            !S->getValueOperand()->getType()->isIntegerTy(32))
          fail(I, "storage store is not a U32 word; run clumsy-spirv-storage-words "
                  "after the last InstCombine");
        // Signed arithmetic is legal with its ordinary type requirements.
        // These remaining cases are Vulkan/backend constraints, independent
        // of the optional WGSL translator's signedness and comparison limits.
        if (I.getOpcode() == Instruction::SRem)
          fail(I, "signed remainder needs unsigned-magnitude lowering on baseline Vulkan; "
                  "run clumsy-spirv-signed-ops after the last InstCombine");
        if (auto *Call = dyn_cast<IntrinsicInst>(&I);
            Call && (Call->getIntrinsicID() == Intrinsic::fptosi_sat ||
                     Call->getIntrinsicID() == Intrinsic::fptoui_sat))
          fail(I, "saturating conversion needs explicit lowering; LLVM 23 emits the "
                  "Kernel-only SaturatedConversion decoration");
        if (auto *Compare = dyn_cast<FCmpInst>(&I);
            Compare && (Compare->getPredicate() == FCmpInst::FCMP_ORD ||
                        Compare->getPredicate() == FCmpInst::FCMP_UNO))
          fail(I, "NaN test needs explicit lowering; LLVM 23 emits Kernel-only "
                  "OpOrdered/OpUnordered; run clumsy-spirv-float-compares");
        if (auto *G = dyn_cast<GetElementPtrInst>(&I);
            G && G->getPointerAddressSpace() == StorageAddressSpace)
          fail(I, "resource GEP survived access lowering");
        if (any_of(I.operands(), [](const Use &U) {
              return U->getType()->isPointerTy() &&
                     U->getType()->getPointerAddressSpace() == WorkgroupAddressSpace;
            })) {
          // Leaves and the atomic stage read and update words atomically;
          // nothing may be volatile or wider than a word.
          auto *L = dyn_cast<LoadInst>(&I);
          auto *S = dyn_cast<StoreInst>(&I);
          auto *R = dyn_cast<AtomicRMWInst>(&I);
          bool Word = isWorkgroupWord(&I);
          if (L && !L->isVolatile() && L->getType()->isIntegerTy(32))
            Word = isWorkgroupWord(L->getPointerOperand());
          if (S && !S->isVolatile() && S->getValueOperand()->getType()->isIntegerTy(32))
            Word = isWorkgroupWord(S->getPointerOperand());
          if (R && !R->isVolatile() && R->getType()->isIntegerTy(32))
            Word = isWorkgroupWord(R->getPointerOperand());
          if (sharedMatrixAccess(I))
            Word = isWorkgroupWord(I.getOperand(0));
          if (!Word)
            fail(I, "workgroup pointer use is not a U32 word access of a "
                    "shared-memory declaration; run clumsy-spirv-word-arrays "
                    "after the last InstCombine");
        }
        if (auto *Call = dyn_cast<CallBase>(&I)) {
          if (isa<MemIntrinsic>(Call))
            fail(I, "memory intrinsic survived scalar access lowering");
          Function *Callee = Call->getCalledFunction();
          if (!Callee) fail(I, "indirect function calls are unsupported");
          if (Callee->getName() == "__clumsy_spv_unsupported_packet")
            fail(I, "selected kernel's packet has no ShaderArg form");
          if (Callee->getName() == "__clumsy_spv_unsupported_workgroup")
            fail(I, "workgroup size must match the required logical subgroups");
          if (Callee->getName() == "__clumsy_spv_unsupported_workers")
            fail(I, "workgroup size must cover all active workers");
          if (Callee->getName().starts_with("__clumsy_spv_unsupported_"))
            fail(I, "requested an unsupported cooperative or atomic operation");
          if (!Callee->isIntrinsic() && Callee->isDeclaration() &&
              !(has(Native, NativeSubgroup) && Callee->getName().starts_with("__clumsy_matrix_")))
            fail(I, "unresolved shader function: " + Callee->getName());
          if (auto *II = dyn_cast<IntrinsicInst>(Call)) {
            if (II->getIntrinsicID() == Intrinsic::trap ||
                II->getIntrinsicID() == Intrinsic::debugtrap)
              fail(I, "panic or trap path survived shader specialization");
            if (II->getIntrinsicID() == Intrinsic::fshr ||
                II->getIntrinsicID() == Intrinsic::fshl)
              fail(I, "funnel shift survived late legalization; do not rerun "
                      "InstCombine after expanding byte-access leaves");
            if (II->getIntrinsicID() == Intrinsic::round)
              fail(I, "round with an implementation-defined tie survived late "
                      "legalization; run clumsy-spirv-float-rounding after the "
                      "last pass that can form llvm.round");
            if ((II->getIntrinsicID() == Intrinsic::usub_sat ||
                 II->getIntrinsicID() == Intrinsic::uadd_sat) &&
                II->getType()->isIntegerTy(32))
              fail(I, "unsigned saturating arithmetic survived late legalization; "
                      "run clumsy-spirv-signed-ops after the last InstCombine");
          }
        }
      }
    }
    return PreservedAnalyses::all();
  }
};
} // namespace

#ifdef _WIN32
extern "C" __declspec(dllexport) PassPluginLibraryInfo llvmGetPassPluginInfo() {
#else
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
#endif
  return {LLVM_PLUGIN_API_VERSION, "clumsy-spirv", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "clumsy-spirv-discover") MPM.addPass(Discover());
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-prepare"))
                    MPM.addPass(Prepare(*Native));
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-verify"))
                    MPM.addPass(Verify(*Native));
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-float-controls"))
                    MPM.addPass(FloatControls(*Native));
                  else if (Name == "clumsy-spirv-constant-tables")
                    MPM.addPass(ConstantTables());
                  else if (Name == "clumsy-spirv-inline-narrow")
                    MPM.addPass(InlineNarrow());
                  else if (Name == "clumsy-spirv-word-divisions")
                    MPM.addPass(WordDivisions());
                  else return false;
                  return true;
                });
            PB.registerPipelineParsingCallback(
                [](StringRef Name, FunctionPassManager &FPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (auto Native = nativeOf(Name, "clumsy-spirv-accesses"))
                    FPM.addPass(Accesses(*Native));
                  else if (Name == "clumsy-spirv-selected-accesses") FPM.addPass(SelectedAccesses());
                  else if (Name == "clumsy-spirv-private-choices") FPM.addPass(SelectedAccesses(true));
                  else if (Name == "clumsy-spirv-packet-copies") FPM.addPass(PacketCopies());
                  else if (Name == "clumsy-spirv-private-storage") FPM.addPass(PrivateStorage());
                  else if (Name == "clumsy-spirv-packed-vectors") FPM.addPass(PackedVectors());
                  else if (Name == "clumsy-spirv-wide-compares") FPM.addPass(WideComparisons());
                  else if (Name == "clumsy-spirv-atomics") FPM.addPass(Atomics());
                  else if (Name == "clumsy-spirv-word-arrays") FPM.addPass(WordArrays());
                  else if (Name == "clumsy-spirv-storage-words") FPM.addPass(StorageWords());
                  else if (Name == "clumsy-spirv-signed-ops") FPM.addPass(SignedOps());
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-numeric-conversions"))
                    FPM.addPass(NumericConversions(*Native));
                  else if (Name == "clumsy-spirv-float-compares") FPM.addPass(FloatCompares());
                  else if (Name == "clumsy-spirv-bit-scans") FPM.addPass(BitScans());
                  else if (Name == "clumsy-spirv-narrow-integers") FPM.addPass(NarrowIntegers());
                  else if (Name == "clumsy-spirv-float-extrema") FPM.addPass(FloatExtrema());
                  else if (Name == "clumsy-spirv-copysign") FPM.addPass(FloatCopysign());
                  else if (Name == "clumsy-spirv-float-rounding") FPM.addPass(FloatRounding());
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-multiply-high"))
                    FPM.addPass(MultiplyHigh(*Native));
                  else if (auto Native = nativeOf(Name, "clumsy-spirv-word-pairs"))
                    FPM.addPass(WordPairs(*Native));
                  else return false;
                  return true;
                });
          }};
}
