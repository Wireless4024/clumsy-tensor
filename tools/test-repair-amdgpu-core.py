#!/usr/bin/env python3
"""Core-container regression tests; no GPU or third-party modules needed.
Run: python3 tools/test-repair-amdgpu-core.py
"""
from pathlib import Path
import hashlib, json, stat, struct, subprocess, sys, tempfile, unittest

SCRIPT = Path(__file__).with_name('repair-amdgpu-core.py')
ELF = struct.Struct('<16sHHIQQQIHHHHHH')
PHDR = struct.Struct('<IIQQQQQQ')
TEXT = bytes(range(1, 65))


def header(kind, count):
    return ELF.pack(b'\x7fELF\x02\x01\x01' + bytes(9), kind, 224, 1, 0,
        ELF.size, 0, 0, ELF.size, PHDR.size, count, 0, 0, 0)


def fixtures(loads, padded=False):
    image_offset = ELF.size + PHDR.size
    image = header(3, 1) + PHDR.pack(1, 5, image_offset, 32, 0, len(TEXT), len(TEXT), 16) + TEXT
    note = struct.pack('<III', 7, 8, 0x21) + b'AMDGPU\0\0' + bytes(8)
    payloads = [note, bytes(32) + TEXT] + [b'\xa5' * 32] * (loads - 1)
    position = ELF.size + PHDR.size * len(payloads)
    headers, packed = [], []
    for i, data in enumerate(payloads):
        alignment = 2 if i == 0 else 4
        offset = (position + (1 << alignment) - 1) & -(1 << alignment)
        headers.append(PHDR.pack(4 if i == 0 else 1, 0 if i == 0 else 3,
            offset, 0 if i == 0 else 0x100000 * i, 0, len(data), len(data), alignment))
        packed.append(position)
        position += len(data)
    size = (position + 15) & -16
    core = bytearray(header(4, len(payloads)) + b''.join(headers) + bytes(size - packed[0]))
    expected = bytearray(core)
    for i, data in enumerate(payloads):
        offset = PHDR.unpack(headers[i])[2] if padded else packed[i]
        core[offset:offset + len(data)] = data
    expected[:] = core
    if not padded:
        for i, offset in enumerate(packed):
            struct.pack_into('<Q', expected, ELF.size + i * PHDR.size + 8, offset)
    return image, bytes(core), bytes(expected)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='amdgpu-core-test-')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / 'gpu.core'
        self.image = self.root / 'saved.hsaco'
        self.output = self.root / 'fixed.core'

    def install(self, loads=1, padded=False):
        image, core, expected = fixtures(loads, padded)
        self.image.write_bytes(image)
        self.source.write_bytes(core)
        return core, expected

    def run_tool(self, source=None, output=None):
        return subprocess.run([sys.executable, str(SCRIPT), str(source or self.source),
            '--image', str(self.image), '--output', str(output or self.output)],
            text=True, capture_output=True, timeout=15)

    def test_repairs_both_observed_shifts_and_is_idempotent(self):
        for loads, shift in [(1, 4), (2, 12)]:
            with self.subTest(shift=shift):
                core, expected = self.install(loads)
                result = self.run_tool()
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report['status'], 'repaired')
                self.assertEqual({c['old_offset'] - c['new_offset'] for c in report['changed_fields']}, {shift})
                self.assertEqual(self.output.read_bytes(), expected)
                self.assertEqual(self.source.read_bytes(), core)
                self.assertEqual(report['source_sha256'], hashlib.sha256(core).hexdigest())
                self.assertTrue(report['payloads_identical'] and report['original_sha256_unchanged'])
                self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
                again = self.root / 'again.core'
                result = self.run_tool(self.output, again)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['status'], 'unchanged')
                self.assertFalse(again.exists())
                self.output.unlink()

    def test_padded_core_is_left_alone(self):
        core, _ = self.install(padded=True)
        result = self.run_tool()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['status'], 'unchanged')
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), core)

    def test_unverified_or_truncated_capture_is_refused(self):
        for bad_image in (True, False):
            with self.subTest(bad_image=bad_image):
                self.install()
                path = self.image if bad_image else self.source
                data = path.read_bytes()
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]) if bad_image else data[:-1])
                core = self.source.read_bytes()
                result = self.run_tool()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.source.read_bytes(), core)

    def test_existing_output_and_in_place_repair_are_refused(self):
        core, _ = self.install()
        self.output.write_bytes(b'keep')
        for output in (self.output, self.source):
            result = self.run_tool(output=output)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.source.read_bytes(), core)
            self.assertEqual(self.output.read_bytes(), b'keep')


if __name__ == '__main__':
    unittest.main()
