#ifndef CLUMSY_NATIVE_NOALIAS_H
#include "noalias.h"
#endif
#include "llvm/Plugins/PassPlugin.h"

#ifdef _WIN32
extern "C" __declspec(dllexport) llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
#else
extern "C" LLVM_ATTRIBUTE_WEAK llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
#endif
  return {LLVM_PLUGIN_API_VERSION, "clumsy-native", LLVM_VERSION_STRING,
          [](llvm::PassBuilder &PB) { clumsy::registerReadOnlyInputs(PB); }};
}
