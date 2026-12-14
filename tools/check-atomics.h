// Independent host oracle for tools/atomics-kernels.rs, shared by the CUDA and
// HIP checkers. The driver-specific file supplies allocation, copies and a
// single workgroup of 128 work-items; this header owns inputs and expectations.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace atomics_check {
constexpr uint32_t WORKGROUP_SIZE = 128;

struct Buffer { std::vector<uint8_t> bytes; };
// Arguments are passed as a packed record for module launches: pointers are
// eight bytes, scalars four, each naturally aligned.
struct Launch {
    std::string name;
    std::vector<Buffer*> buffers;   // device copies, uploaded before and downloaded after
    std::vector<uint32_t> scalars;  // trailing u32 arguments
};
// Implemented by the driver file: launch one workgroup with the
// buffers (in argument order) followed by the scalars. Returns false when the
// image lacks the entry (AMD images omit the shared-memory entries).
bool launch(const Launch& launch);

inline void expect(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }
template <class T> std::vector<T> as(const Buffer& b) {
    std::vector<T> values(b.bytes.size() / sizeof(T)); std::memcpy(values.data(), b.bytes.data(), values.size() * sizeof(T)); return values;
}
template <class T> Buffer of(const std::vector<T>& values) {
    Buffer b; b.bytes.resize(values.size() * sizeof(T)); std::memcpy(b.bytes.data(), values.data(), b.bytes.size()); return b;
}
template <class T> void permutation(std::vector<T> values, const std::string& what) {
    std::sort(values.begin(), values.end());
    for (uint32_t i = 0; i < WORKGROUP_SIZE; i++) expect(values[i] == T(i), what + ": previous values are not a permutation of 0..127");
}

template <class T> uint64_t rmw_case(const std::string& name, uint32_t scope, uint32_t order, bool wide) {
    std::vector<T> table(8, 0); table[3] = T(~T(0)); table[6] = T(~T(0));
    Buffer t = of(table), out = of(std::vector<T>(WORKGROUP_SIZE * 8, T(0x5a)));
    Launch l{name, {&t, &out}, {scope, order}}; expect(launch(l), name + " missing");
    auto final_values = as<T>(t), previous = as<T>(out); uint64_t checks = 0;
    // Work-items only touch the low 32 bits of the or/and words.
    T expected[8] = {T(128), T(127 * 3), T(0xffffffffu), T(1000 - 127), T(0), T(T(0) - T(256)), wide ? T(~T(0xffffffffu)) : T(0), T(0)};
    for (int i = 0; i < 7; i++) { expect(final_values[i] == expected[i], name + ": final word " + std::to_string(i)); checks++; }
    expect(final_values[7] >= 1 && final_values[7] <= 128, name + ": exchange final"); checks++;
    std::vector<T> adds, exchanges{final_values[7]};
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) { adds.push_back(previous[item * 8]); exchanges.push_back(previous[item * 8 + 7]); }
    permutation(adds, name + " add"); checks += WORKGROUP_SIZE;
    std::sort(exchanges.begin(), exchanges.end());
    for (uint32_t i = 0; i <= WORKGROUP_SIZE; i++) expect(exchanges[i] == T(i), name + ": exchange chain is not 0..128"); checks += WORKGROUP_SIZE + 1;
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) {
        expect((previous[item * 8 + 1] <= T(127 * 3)), name + ": max previous"); checks++;
        expect(previous[item * 8 + 3] >= T(1000 - 127), name + ": min previous"); checks++;
    }
    return checks;
}
template <class T> uint64_t signed_case(const std::string& name) {
    Buffer t = of(std::vector<T>(3, 0)), out = of(std::vector<T>(WORKGROUP_SIZE * 3, 77));
    Launch l{name, {&t, &out}, {}}; expect(launch(l), name + " missing");
    auto f = as<T>(t), previous = as<T>(out); uint64_t checks = 3;
    expect(f[0] == 63 && f[1] == -63 && f[2] == -128, name + ": signed finals " + std::to_string(f[0]) + " " + std::to_string(f[1]) + " " + std::to_string(f[2]));
    std::vector<T> adds; for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) adds.push_back(previous[item * 3 + 2]);
    std::sort(adds.begin(), adds.end());
    for (uint32_t i = 0; i < WORKGROUP_SIZE; i++) { expect(adds[i] == T(-int64_t(WORKGROUP_SIZE) + 1 + int64_t(i)), name + ": add chain"); checks++; }
    return checks;
}
template <class T> uint64_t float_case(const std::string& name) {
    Buffer t = of(std::vector<T>(3, T(0))), out = of(std::vector<T>(WORKGROUP_SIZE * 3, T(-1)));
    Launch l{name, {&t, &out}, {}}; expect(launch(l), name + " missing");
    auto f = as<T>(t), previous = as<T>(out); uint64_t checks = 3;
    expect(f[0] == T(8128 + 64), name + ": float add sum"); expect(f[1] == T(-128), name + ": float sub");
    expect(f[2] >= T(0) && f[2] <= T(127), name + ": float exchange");
    std::vector<T> exchanges{f[2]}; for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) exchanges.push_back(previous[item * 3 + 2]);
    std::sort(exchanges.begin(), exchanges.end());
    expect(exchanges[0] == T(0) && exchanges[1] == T(0), name + ": exchange chain start");
    for (uint32_t i = 2; i <= WORKGROUP_SIZE; i++) { expect(exchanges[i] == T(i - 1), name + ": exchange chain"); checks++; }
    return checks;
}
// `flushes`: the target's global F32 atomic add flushes subnormals (PTX does;
// AMD and shared memory retain them, docs/src/kernels/memory.md).
inline uint64_t subnormal_case(bool flushes) {
    Buffer t = of(std::vector<float>(3, 0.0f));
    Launch l{"subnormal_f32", {&t}, {}}; expect(launch(l), "subnormal_f32 missing");
    auto bits = as<uint32_t>(t);
    for (int i = 0; i < 3; i++)
        expect(bits[i] == (flushes ? 0u : WORKGROUP_SIZE), "subnormal_f32: scope " + std::to_string(i) + " bits " + std::to_string(bits[i]));
    return 3;
}
template <class T> uint64_t cas_case(const std::string& name, uint32_t scope) {
    Buffer c = of(std::vector<T>(1, 0)), out = of(std::vector<T>(WORKGROUP_SIZE, T(999)));
    Launch l{name, {&c, &out}, {scope}}; expect(launch(l), name + " missing");
    expect(as<T>(c)[0] == T(WORKGROUP_SIZE), name + ": counter"); permutation(as<T>(out), name); return WORKGROUP_SIZE + 1;
}
inline uint64_t load_store_case(uint32_t scope, uint32_t order) {
    Buffer t = of(std::vector<uint32_t>(WORKGROUP_SIZE, 0)), out = of(std::vector<uint32_t>(WORKGROUP_SIZE, 0));
    Launch l{"load_store", {&t, &out}, {scope, order}}; expect(launch(l), "load_store missing");
    auto f = as<uint32_t>(t), o = as<uint32_t>(out);
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) expect(f[item] == item * 7 + 1 && o[item] == item * 7 + 1, "load_store: slot " + std::to_string(item));
    return WORKGROUP_SIZE * 2;
}
inline uint64_t handoff_case(bool& present) {
    Buffer t = of(std::vector<uint32_t>(WORKGROUP_SIZE, 0)), out = of(std::vector<uint32_t>(WORKGROUP_SIZE, 0));
    Launch l{"handoff", {&t, &out}, {}}; present = launch(l); if (!present) return 0;
    auto o = as<uint32_t>(out);
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) expect(o[item] == ((item + 1) % WORKGROUP_SIZE) * 7 + 1, "handoff: slot " + std::to_string(item));
    return WORKGROUP_SIZE;
}
inline uint64_t shared_case(bool& present) {
    Buffer out = of(std::vector<uint32_t>(8 + WORKGROUP_SIZE, 0x5a)), wide = of(std::vector<uint64_t>(2, 0x5a));
    Launch l{"shared_atomics", {&out, &wide}, {}}; present = launch(l); if (!present) return 0;
    auto o = as<uint32_t>(out); auto w = as<uint64_t>(wide);
    uint32_t expected[7] = {128, 127 * 3, 0xffffffffu, 1000 - 127, 0, uint32_t(0) - 256u, 0};
    for (int i = 0; i < 7; i++) expect(o[i] == expected[i], "shared_atomics: word " + std::to_string(i));
    expect(o[7] >= 1 && o[7] <= 128, "shared_atomics: exchange");
    permutation(std::vector<uint32_t>(o.begin() + 8, o.end()), "shared_atomics add");
    expect(w[0] == 8256 && w[1] == WORKGROUP_SIZE, "shared_atomics: u64 words");
    return 10 + WORKGROUP_SIZE;
}
inline uint64_t shared_scoped_case(uint32_t scope, uint32_t order, bool& present) {
    Buffer out = of(std::vector<uint32_t>(132, 0x5a));
    Launch l{"shared_scoped", {&out}, {scope, order}}; present = launch(l); if (!present) return 0;
    auto o = as<uint32_t>(out);
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) expect(o[item] == item * 7 + 1, "shared_scoped: slot " + std::to_string(item));
    expect(o[128] == WORKGROUP_SIZE && o[129] == WORKGROUP_SIZE, "shared_scoped: add/compare-exchange counters");
    float sum; std::memcpy(&sum, &o[130], 4); expect(sum == 8192.0f, "shared_scoped: f32 sum");
    expect(int32_t(o[131]) == 64 - 127, "shared_scoped: signed minimum");
    return WORKGROUP_SIZE + 4;
}
// 32-byte rows with 64 bytes of slack for spanning reads at the end.
inline uint64_t unaligned_case(const std::string& name, uint32_t skew, bool& present) {
    std::vector<uint8_t> input(WORKGROUP_SIZE * 32 + 64); for (size_t i = 0; i < input.size(); i++) input[i] = uint8_t(i * 7 + 3 + skew);
    Buffer in = of(input), out = of(std::vector<uint8_t>(WORKGROUP_SIZE * 48 + 64, 0xa5));
    Launch l{name, {&in, &out}, {skew}}; present = launch(l); if (!present) return 0;
    auto o = as<uint8_t>(out); uint64_t checks = 0;
    for (uint32_t item = 0; item < WORKGROUP_SIZE; item++) {
        const uint8_t* row = &input[item * 32 + skew]; const uint8_t* result = &o[item * 48 + skew];
        for (size_t i = 0; i < 34; i++) { expect(result[i] == row[i], name + ": work-item " + std::to_string(item) + " byte " + std::to_string(i)); checks++; }
        for (size_t i = 34; i < 48 - skew; i++) { expect(result[i] == 0xa5, name + ": overwrite past the row"); checks++; }
        for (size_t i = 0; i < skew; i++) { expect(o[item * 48 + i] == 0xa5, name + ": overwrite before the row"); checks++; }
    }
    for (size_t i = WORKGROUP_SIZE * 48; i < o.size(); i++) { expect(o[i] == 0xa5, name + ": overwrite past the last row"); checks++; }
    return checks;
}

inline uint64_t run_all(bool& shared_present, bool flushes_global_f32_subnormals) {
    uint64_t checks = 0; bool present;
    for (uint32_t scope = 0; scope < 3; scope++) for (uint32_t order = 0; order < 5; order++) {
        checks += rmw_case<uint32_t>("rmw_u32", scope, order, false);
        checks += rmw_case<uint64_t>("rmw_u64", scope, order, true);
        checks += load_store_case(scope, order);
        checks += shared_scoped_case(scope, order, present);
        expect(present == shared_present || scope + order == 0, "inconsistent shared entries");
        if (scope + order == 0) shared_present = present;
    }
    checks += signed_case<int32_t>("rmw_i32") + signed_case<int64_t>("rmw_i64");
    checks += float_case<float>("rmw_f32") + float_case<double>("rmw_f64");
    checks += subnormal_case(flushes_global_f32_subnormals);
    for (uint32_t scope = 0; scope < 3; scope++)
        checks += cas_case<uint32_t>("cas_u32", scope) + cas_case<uint64_t>("cas_u64", scope);
    for (uint32_t skew = 0; skew < 14; skew++) { checks += unaligned_case("unaligned_global", skew, present); expect(present, "unaligned_global missing"); }
    checks += handoff_case(present); expect(present == shared_present, "inconsistent shared entries");
    bool shared_atomics_present = false; checks += shared_case(shared_atomics_present);
    for (uint32_t skew = 0; skew < 14; skew++) { checks += unaligned_case("unaligned_shared", skew, present); expect(present == shared_present, "inconsistent shared entries"); }
    expect(shared_atomics_present == shared_present, "inconsistent shared entries");
    return checks;
}
}  // namespace atomics_check
