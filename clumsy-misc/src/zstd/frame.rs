//! The frame entry from the host: its scratch allocated once as one arena with
//! the cursor beside it, then a launch per round. The host never sees a block;
//! it submits the content and an output buffer and reads the cursor back.
//! `compress_resident` runs the rounds over a host input, draining the frame
//! through an output of a chosen size, and is what the tests hold against `compress`.
use super::{
    CompressOptions,
    Parse,
};
use anyhow::{
    Context as _,
    ensure,
};
use clumsy_compute::memory::{
    Global,
    Memory,
    ReadWrite,
};
use clumsy_misc_kernels::zstd::block::{
    GREEDY,
    LAZY,
    OPTIMAL,
};
use clumsy_misc_kernels::zstd::frame::{
    BARRIER_WORDS,
    CONSUMED,
    CURSOR_WORDS,
    DELIVERED,
    FINISHED,
    FrameArgs,
    Layout,
    STATE,
    UNKNOWN_SIZE,
    clumsy_zstd_frame,
};
use clumsy_tensor::{
    Device,
    Result,
};

/// What one round reports from the cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    /// Frame bytes the round wrote to the output.
    pub delivered: usize,
    /// Content bytes encoded into blocks so far.
    pub consumed: u64,
    /// Every byte of the frame has been delivered.
    pub finished: bool,
}

/// Memory the entry works in: host memory with the CPU owner, the device's with a GPU owner.
enum Bytes {
    Host(Vec<u64>),
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Device(crate::buffer::Buffer),
}
impl Bytes {
    /// `bytes` the entry writes before it reads.
    fn new(device: &Device, bytes: usize) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Host(vec![0u64; bytes.div_ceil(size_of::<u64>())])),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::new(device, bytes)?)),
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            other => crate::words::unsupported(other),
        }
    }
    fn zeroed(device: &Device, bytes: usize) -> Result<Self> {
        match device {
            Device::Cpu => Self::new(device, bytes),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::upload(device, &vec![0u8; bytes])?)),
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            other => crate::words::unsupported(other),
        }
    }
}

/// Byte offsets of the entry's buffers within the arena, each at an aligned start.
#[derive(Clone, Copy)]
struct Arena {
    keys: usize,
    positions: usize,
    sorted_keys: usize,
    sorted_positions: usize,
    counts: usize,
    matches: usize,
    sequences: usize,
    literals: usize,
    slots: usize,
    sizes: usize,
    opt: usize,
    block_counts: usize,
    offsets: usize,
    ring: usize,
    total: usize,
}
impl Arena {
    const ALIGN: usize = 256;
    fn new(layout: &Layout) -> Self {
        let mut total = 0;
        let mut take = |bytes: usize| {
            let at = total;
            total += bytes.next_multiple_of(Self::ALIGN);
            at
        };
        let (keys, positions, sorted_keys, sorted_positions) = (
            take(layout.pairs),
            take(layout.pairs),
            take(layout.pairs),
            take(layout.pairs),
        );
        let (counts, matches, sequences, literals, slots) = (
            take(layout.counts),
            take(layout.matches),
            take(layout.sequences),
            take(layout.literals),
            take(layout.slots),
        );
        let (sizes, opt, block_counts, offsets, ring) = (
            take(layout.sizes),
            take(layout.opt),
            take(layout.block_counts),
            take(layout.offsets),
            take(layout.ring),
        );
        Self {
            keys,
            positions,
            sorted_keys,
            sorted_positions,
            counts,
            matches,
            sequences,
            literals,
            slots,
            sizes,
            opt,
            block_counts,
            offsets,
            ring,
            total,
        }
    }
}

/// A frame in progress on one owner: the entry's scratch and cursor, and the options as it takes them.
pub struct Encoder {
    device: Device,
    options: FrameArgs,
    arena: Arena,
    scratch: Bytes,
    cursor: Bytes,
    consumed: u64,
    /// Where the content submitted so far ends, and where it was declared to end.
    fed: u64,
    end: Option<u64>,
    finished: bool,
}
impl Encoder {
    /// Scratch for `options` on `device`; `content_size` goes into the header
    /// when it is known, as `compress` writes it, and a frame of unknown size
    /// leaves it out, as the zstd command does when streaming.
    pub fn new(device: &Device, options: &CompressOptions, content_size: Option<u64>) -> Result<Self> {
        let finder = options.check()?;
        let mut prefixes = 0u64;
        for (tier, &prefix) in finder.tiers().iter().enumerate() {
            prefixes |= u64::from(prefix) << (8 * tier);
        }
        let strategy = match options.parse {
            Parse::Greedy => GREEDY,
            Parse::Lazy => LAZY,
            Parse::Optimal => OPTIMAL,
        };
        fn null<T>() -> Global<T, ReadWrite> {
            Global::new_mut(core::ptr::null_mut())
        }
        let args = FrameArgs {
            cursor: null(),
            barrier: null(),
            input: Global::new(core::ptr::null()),
            output: null(),
            ring: null(),
            keys: null(),
            positions: null(),
            sorted_keys: null(),
            sorted_positions: null(),
            counts: null(),
            matches: null(),
            sequences: null(),
            literals: null(),
            slots: null(),
            sizes: null(),
            opt: null(),
            block_counts: null(),
            offsets: null(),
            len: 0,
            content_base: 0,
            capacity: 0,
            content_size: content_size.unwrap_or(UNKNOWN_SIZE),
            segment_bytes: 1 << options.segment_log,
            prefixes,
            block_bytes: 1 << options.block_log,
            window_log: finder.window_log,
            hash_bits: finder.hash_bits,
            long_hash_bits: finder.long_hash_bits,
            depth: finder.depth,
            sufficient: finder.sufficient,
            strategy,
            passes: options.passes,
            min_match: options.min_match,
            checksum: u32::from(options.checksum),
            final_input: 0,
            grid: 0,
        };
        args.check().context("the frame entry rejects the options")?;
        let arena = Arena::new(&args.layout());
        let scratch = Bytes::new(device, arena.total)?;
        let cursor = Self::fresh_cursor(device)?;
        Ok(Self {
            device: device.clone(),
            options: args,
            arena,
            scratch,
            cursor,
            consumed: 0,
            fed: 0,
            end: None,
            finished: false,
        })
    }
    fn fresh_cursor(device: &Device) -> Result<Bytes> {
        Bytes::zeroed(
            device,
            CURSOR_WORDS * size_of::<u64>() + BARRIER_WORDS * size_of::<u32>(),
        )
    }
    /// Workgroups per launch, or zero for all resident workgroups. Planning
    /// rejects a count that exceeds the entry's residency limit.
    pub fn set_grid(&mut self, grid: u32) {
        self.options.grid = grid;
    }
    /// Begin another frame with the same scratch.
    pub fn restart(&mut self) -> Result<()> {
        self.cursor = Self::fresh_cursor(&self.device)?;
        self.consumed = 0;
        self.fed = 0;
        self.end = None;
        self.finished = false;
        Ok(())
    }
    /// Content bytes encoded into blocks so far.
    pub fn consumed(&self) -> u64 {
        self.consumed
    }
    pub fn finished(&self) -> bool {
        self.finished
    }
    /// The launch a GPU owner would make, with all workgroups resident at once.
    pub fn plan(&self) -> Result<clumsy_compute::launch::LaunchDecision> {
        self.device
            .plan(&crate::MISC, &clumsy_zstd_frame::TYPED, &self.options, &())
    }

    /// Content may only grow between rounds, and once declared final it is fixed.
    fn prepare(&mut self, content_base: u64, len: usize, final_input: bool, capacity: usize) -> Result<()> {
        ensure!(!self.finished, "the frame is finished");
        ensure!(capacity > 0, "the output needs at least one byte");
        let end = content_base + len as u64;
        ensure!(
            content_base.is_multiple_of(u64::from(self.options.block_bytes)),
            "the content base {content_base} is not on a block boundary"
        );
        ensure!(
            content_base <= self.consumed && end >= self.consumed,
            "content {content_base}..{end} does not reach the consumed position {}",
            self.consumed
        );
        ensure!(
            end >= self.fed,
            "content ends at {end}, before the {} bytes submitted so far",
            self.fed
        );
        if let Some(declared) = self.end {
            ensure!(
                final_input && end == declared,
                "content {content_base}..{end} after the end was declared at {declared}"
            );
        }
        if self.options.content_size != UNKNOWN_SIZE {
            ensure!(
                end <= self.options.content_size && (!final_input || end == self.options.content_size),
                "content {content_base}..{end} does not fit the pledged size {}",
                self.options.content_size
            );
        }
        // A rejected round leaves nothing behind; the accepted one is recorded.
        if final_input {
            self.end = Some(end);
        }
        self.fed = end;
        Ok(())
    }
    /// The arguments of one launch over the arena at `scratch`, the cursor words at `cursor`.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        options: &FrameArgs,
        arena: &Arena,
        scratch: *mut u8,
        cursor: *mut u8,
        input: *const u8,
        len: usize,
        content_base: u64,
        final_input: bool,
        output: *mut u8,
        capacity: usize,
    ) -> FrameArgs {
        let at = |offset: usize| Global::new_mut(scratch.wrapping_add(offset));
        FrameArgs {
            cursor: Global::new_mut(cursor.cast()),
            barrier: Global::new_mut(cursor.wrapping_add(CURSOR_WORDS * size_of::<u64>()).cast()),
            input: Global::new(input),
            output: Global::new_mut(output),
            ring: at(arena.ring),
            keys: at(arena.keys).cast(),
            positions: at(arena.positions).cast(),
            sorted_keys: at(arena.sorted_keys).cast(),
            sorted_positions: at(arena.sorted_positions).cast(),
            counts: at(arena.counts).cast(),
            matches: at(arena.matches).cast(),
            sequences: at(arena.sequences).cast(),
            literals: at(arena.literals),
            slots: at(arena.slots),
            sizes: at(arena.sizes).cast(),
            opt: at(arena.opt).cast(),
            block_counts: at(arena.block_counts).cast(),
            offsets: at(arena.offsets).cast(),
            len: len as u64,
            content_base,
            capacity: capacity as u64,
            final_input: u32::from(final_input),
            ..*options
        }
    }
    fn report(&mut self) -> Result<Round> {
        let words: Vec<u64> = match &self.cursor {
            Bytes::Host(words) => words.clone(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Bytes::Device(buffer) => {
                // The upload initialized every byte and the entry only overwrites words.
                let bytes = unsafe { buffer.download()? };
                bytes
                    .as_chunks::<{ size_of::<u64>() }>()
                    .0
                    .iter()
                    .map(|word| u64::from_ne_bytes(*word))
                    .collect()
            }
        };
        let round = Round {
            delivered: words[DELIVERED] as usize,
            consumed: words[CONSUMED],
            finished: words[STATE] & FINISHED != 0,
        };
        self.consumed = round.consumed;
        self.finished = round.finished;
        Ok(round)
    }

    /// One dispatch on the CPU owner: `input` is the content from frame
    /// position `content_base`, final or not, and the frame goes into
    /// `output` as far as it has room.
    pub fn round_host(
        &mut self,
        input: &[u8],
        content_base: u64,
        final_input: bool,
        output: &mut [u8],
    ) -> Result<Round> {
        self.prepare(content_base, input.len(), final_input, output.len())?;
        let (scratch, cursor) = match (&mut self.scratch, &mut self.cursor) {
            (Bytes::Host(scratch), Bytes::Host(cursor)) => {
                (scratch.as_mut_ptr().cast::<u8>(), cursor.as_mut_ptr().cast::<u8>())
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => anyhow::bail!("{:?} runs device rounds", self.device),
        };
        let args = Self::fill(
            &self.options,
            &self.arena,
            scratch,
            cursor,
            input.as_ptr(),
            input.len(),
            content_base,
            final_input,
            output.as_mut_ptr(),
            output.len(),
        );
        // Every pointee is a live vector or slice of the extent the entry takes; the CPU runs one workgroup.
        unsafe { clumsy_zstd_frame::TYPED.dispatch(args) };
        self.report()
    }
    /// One launch on a GPU owner: the first `len` bytes of `input` are the
    /// content from frame position `content_base`, final or not, and the frame
    /// goes into `output` as far as it has room. Nothing but the cursor comes back.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn round_device(
        &mut self,
        input: &crate::buffer::Buffer,
        content_base: u64,
        len: usize,
        final_input: bool,
        output: &mut crate::buffer::Buffer,
    ) -> Result<Round> {
        ensure!(
            len <= input.len(),
            "{len} content bytes exceed the {}-byte input",
            input.len()
        );
        let capacity = output.len();
        self.prepare(content_base, len, final_input, capacity)?;
        let (Bytes::Device(scratch), Bytes::Device(cursor)) = (&mut self.scratch, &mut self.cursor) else {
            anyhow::bail!("the CPU owner runs host rounds")
        };
        {
            let (scratch, _scratch) = scratch.write();
            let (cursor, _cursor) = cursor.write();
            let (source, _source) = input.read();
            let (target, _target) = output.write();
            let args = Self::fill(
                &self.options,
                &self.arena,
                scratch as *mut u8,
                cursor as *mut u8,
                source as *const u8,
                len,
                content_base,
                final_input,
                target as *mut u8,
                capacity,
            );
            // The addresses belong to `device` and their guards live through the submission.
            let decision = unsafe {
                self.device
                    .launch(&crate::MISC, &clumsy_zstd_frame::TYPED, &args, &())?
            };
            ensure!(
                matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                "the frame entry was skipped"
            );
        }
        self.report()
    }
}

/// The frame of `input` from the resident entry, drained through an output of
/// `chunk` bytes per round, with the content size in the header as `compress`
/// writes it: the same bytes as `compress`, without the host assembling them.
pub fn compress_resident(device: &Device, input: &[u8], options: &CompressOptions, chunk: usize) -> Result<Vec<u8>> {
    let mut encoder = Encoder::new(device, options, Some(input.len() as u64))?;
    compress_resident_with(&mut encoder, input, chunk)
}
/// `compress_resident` over a fresh or restarted encoder made for the input's size, or for an unknown one.
pub fn compress_resident_with(encoder: &mut Encoder, input: &[u8], chunk: usize) -> Result<Vec<u8>> {
    ensure!(chunk > 0, "the output needs at least one byte");
    let mut frame = Vec::new();
    match &encoder.device.clone() {
        Device::Cpu => {
            let mut output = vec![0u8; chunk];
            loop {
                let round = encoder.round_host(input, 0, true, &mut output)?;
                frame.extend_from_slice(&output[..round.delivered]);
                if round.finished {
                    break;
                }
                ensure!(
                    round.delivered == chunk,
                    "the frame entry stopped short of filling the output"
                );
            }
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            use crate::buffer::Buffer;
            let source = Buffer::upload(device, input)?;
            let mut output = Buffer::upload(device, &vec![0u8; chunk])?;
            loop {
                let round = encoder.round_device(&source, 0, input.len(), true, &mut output)?;
                // The upload initialized every byte.
                let bytes = unsafe { output.download()? };
                frame.extend_from_slice(&bytes[..round.delivered]);
                if round.finished {
                    break;
                }
                ensure!(
                    round.delivered == chunk,
                    "the frame entry stopped short of filling the output"
                );
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        other => return crate::words::unsupported(other),
    }
    Ok(frame)
}
