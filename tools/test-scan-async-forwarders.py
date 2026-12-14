#!/usr/bin/env python3
"""Check the advisory scanner against real Rust syntax trees."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Forwarders(unittest.TestCase):
    def test_only_whole_function_forwarding_is_reported(self):
        fixture = """// UTF-8: λ
trait Layer {
    async fn direct(&self) -> usize { self.run().await }
    async fn explicit(&self) -> usize { /* comment */ return self.run().await; }
    async fn run(&self) -> usize;
    async fn checked(&self) -> Result<()> { self.work().await?; Ok(()) }
    async fn lease(&self) { let _guard = acquire(); self.work().await }
    async fn discard(&self) { self.run().await; }
    fn not_async(&self) -> impl Future<Output = usize> { async { self.run().await } }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.rs"
            path.write_text(fixture)
            command = [sys.executable, Path(__file__).with_name("scan-async-forwarders.py"), tmp]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            warnings = result.stdout.splitlines()
            self.assertEqual(len(warnings), 2)
            for line, name, warning in zip([3, 4], ["direct", "explicit"], warnings):
                self.assertIn(f"{path}:{line}:", warning)
                self.assertIn(f"`{name}`", warning)


if __name__ == "__main__":
    unittest.main()
