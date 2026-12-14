#!/usr/bin/env python3
"""Repair ROCr GPU-core offsets when aligned headers describe unpadded payloads.

Requires the exact saved HSACO: its executable segments must match at a captured
allocation's base. Only the observed ELF64 AMDGPU layout is supported. Originals
and existing output files are never overwritten; an already-correct core needs
no output. This repairs the capture, not the GPU fault.
"""
from pathlib import Path
from collections import namedtuple
import argparse, hashlib, json, os, struct

ELF = struct.Struct('<16sHHIQQQIHHHHHH')
PHDR = struct.Struct('<IIQQQQQQ')
Segment = namedtuple('Segment', 'kind flags offset address physical size memory_size alignment')
CHUNK = 8 * 1024 * 1024


def read_elf(file, kind):
    header = file.read(ELF.size)
    if len(header) != ELF.size:
        raise ValueError('truncated ELF header')
    h = ELF.unpack(header)
    if h[0][:7] != b'\x7fELF\x02\x01\x01' or h[1:4] != (kind, 224, 1):
        raise ValueError('expected a little-endian ELF64 AMDGPU ' + ('core' if kind == 4 else 'code object'))
    size = os.fstat(file.fileno()).st_size
    if h[8:10] != (ELF.size, PHDR.size) or not 0 < h[10] < 0xffff or h[5] < ELF.size or h[5] + h[9] * h[10] > size:
        raise ValueError('unsupported or truncated program-header table')
    file.seek(h[5])
    segments = [Segment(*PHDR.unpack(file.read(PHDR.size))) for _ in range(h[10])]
    if any(p.offset + p.size > size for p in segments):
        raise ValueError('segment extends beyond the file')
    return h, segments, size


def image_text(path):
    with path.open('rb') as file:
        _, segments, _ = read_elf(file, 3)
        text = []
        for p in segments:
            if p.kind == 1 and p.flags & 1 and p.size:
                file.seek(p.offset)
                text.append((p.address, file.read(p.size)))
    if not text:
        raise ValueError('code object has no executable load segment')
    return text


def matching_allocations(file, segments, offsets, text):
    matches = []
    for p, offset in zip(segments, offsets):
        if p.kind != 1 or not p.flags & 1 or any(address + len(data) > p.size for address, data in text):
            continue
        for address, data in text:
            file.seek(offset + address)
            if file.read(len(data)) != data:
                break
        else:
            matches.append(hex(p.address))
    return matches


def repair(source, image, destination):
    text = image_text(image)
    with source.open('rb') as original:
        h, segments, size = read_elf(original, 4)
        if h[5] != ELF.size or h[6] or h[11] or h[12] or len(segments) < 2:
            raise ValueError('unsupported core layout: expected program headers followed by payloads, without sections')
        header_end = position = h[5] + h[9] * h[10]
        packed, aligned = [], []
        for i, p in enumerate(segments):
            if (p.kind, p.alignment) != ((4, 2) if i == 0 else (1, 4)) or p.size != p.memory_size or not p.size:
                raise ValueError('unsupported core segment layout')
            if i and p.size % 16:
                raise ValueError('load payload size is not a multiple of 16')
            packed.append(position)
            alignment = 1 << p.alignment
            aligned.append((position + alignment - 1) & -alignment)
            position += p.size
        declared = [p.offset for p in segments]
        if declared != packed and declared != aligned:
            raise ValueError('offsets do not describe the observed packed/aligned ROCr layout')
        if size not in (position, (position + 15) & -16):
            raise ValueError('unexpected file length for the payload layout')
        original.seek(packed[0])
        note = original.read(segments[0].size)
        if len(note) < 20:
            raise ValueError('truncated AMDGPU note')
        names, desc, kind = struct.unpack_from('<III', note)
        if (names, kind) != (7, 0x21) or note[12:19] != b'AMDGPU\0' or 20 + ((desc + 3) & -4) != len(note):
            raise ValueError('expected the ROCr AMDGPU core-state note')
        packed_matches = matching_allocations(original, segments, packed, text)
        declared_matches = matching_allocations(original, segments, declared, text)
        if declared_matches:
            if declared != packed and packed_matches:
                raise ValueError('ambiguous image match: refusing to change offsets')
            return {'status': 'unchanged', 'reason': 'executable text matches the declared offsets; no output written',
                    'module_bases': declared_matches}
        if len(packed_matches) != 1 or declared != aligned:
            raise ValueError('exact code object does not uniquely confirm the packed payload layout')
        original.seek(position)
        if any(original.read()):
            raise ValueError('unexpected nonzero bytes after the packed payloads')
        original.seek(0)
        header = original.read(header_end)
        corrected_header = bytearray(header)
        changes = []
        for i, (before, after) in enumerate(zip(declared, packed)):
            if before != after:
                struct.pack_into('<Q', corrected_header, h[5] + i * h[9] + 8, after)
                changes.append({'segment': i, 'old_offset': before, 'new_offset': after})
        # Exclusive creation also rejects in-place use, hard links and existing symlinks.
        fd = os.open(destination, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, 'w+b') as corrected:
                corrected.write(corrected_header)
                digest = hashlib.sha256(header)
                while chunk := original.read(CHUNK):
                    digest.update(chunk)
                    corrected.write(chunk)
                original.seek(0)
                corrected.seek(0)
                verified = hashlib.sha256(original.read(header_end))
                if corrected.read(header_end) != corrected_header:
                    raise ValueError('output header verification failed')
                while chunk := original.read(CHUNK):
                    verified.update(chunk)
                    if corrected.read(len(chunk)) != chunk:
                        raise ValueError('output payload verification failed')
                if corrected.read(1) or verified.digest() != digest.digest():
                    raise ValueError('file length or original changed during repair')
        except BaseException:
            destination.unlink()
            raise
    return {'status': 'repaired', 'source': str(source), 'output': str(destination),
            'source_sha256': digest.hexdigest(), 'changed_fields': changes,
            'changed_bytes': sum(a != b for a, b in zip(header, corrected_header)),
            'module_bases': packed_matches, 'verified_text_bytes': sum(len(data) for _, data in text),
            'payloads_identical': True, 'original_sha256_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('core', type=Path, help='unmodified ROCr GPU core')
    parser.add_argument('--image', type=Path, required=True, help='exact saved HSACO loaded by this process')
    parser.add_argument('--output', type=Path, required=True, help='new corrected GPU-core path; never overwritten')
    args = parser.parse_args()
    try:
        result = repair(args.core, args.image, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'error: {error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
