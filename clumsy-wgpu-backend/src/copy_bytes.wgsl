// The provider's own byte copy, used where WGPU's copies need four-byte
// alignment. It copies `len` bytes from byte `src` of binding 0 to byte `dst`
// of binding 1; packet words are [len, src, dst]. Each invocation owns one
// destination word. A partly covered word is merged with atomic AND and OR,
// so bytes outside the range keep their contents even when another copy owns
// the word's other bytes. The host keeps `dst + len` and `src + len` below 2^31.
@group(0) @binding(0) var<storage, read> input_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_words: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> packet: array<u32>;

fn input_byte(at: u32) -> u32 {
    return (input_words[at >> 2u] >> ((at & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let len = packet[0];
    let src = packet[1];
    let dst = packet[2];
    if len == 0u {
        return;
    }
    let last = (dst + len - 1u) >> 2u;
    let stride = groups.x * 64u;
    for (var word = (dst >> 2u) + id.x; word <= last; word += stride) {
        var value = 0u;
        var mask = 0u;
        for (var lane = 0u; lane < 4u; lane++) {
            let at = word * 4u + lane;
            if at >= dst && at - dst < len {
                value |= input_byte(src + (at - dst)) << (lane * 8u);
                mask |= 0xffu << (lane * 8u);
            }
        }
        if mask == 0xffffffffu {
            atomicStore(&output_words[word], value);
        } else {
            atomicAnd(&output_words[word], ~mask);
            atomicOr(&output_words[word], value);
        }
    }
}
