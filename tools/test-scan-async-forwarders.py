#!/usr/bin/env python3
"""Check the advisory scanner against real Rust syntax trees."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Forwarders(unittest.TestCase):
    def test_only_whole_body_forwarding_is_reported(self):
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
fn callbacks() {
    retry(async |x| run(x).await);
    retry(async move |moved: Vec<Tensor>| { run(&moved[0]).await });
    retry(async || -> Result<()> { return run().await; });
    retry(async |x| { let _guard = acquire(); run(x).await });
    retry(async |x| run(x).await.context("cat"));
    retry(async |x| { run(x).await; });
    retry(async |x| async move { run(x).await });
    retry(|x| run(x));
    retry(async |x| x.cast().await?.contiguous().await);
    retry(async |x| { return run(prepare(x).await?).await; });
    retry(async |x| run(async move { prepare(x).await }).await);
}
async fn two() { Box::pin(run(prepare().await)).await }
async fn nested() { run(async |x| prepare(x).await).await }
async fn boxed() { return Box::pin(run()).await; }
async fn empty() { return; }
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.rs"
            path.write_text(fixture)
            command = [sys.executable, Path(__file__).with_name("scan-async-forwarders.py"), tmp]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            warnings = result.stdout.splitlines()
            expected = [
                (3, "`direct`"), (4, "`explicit`"),
                (12, "async closure"), (13, "async closure"), (14, "async closure"),
                (22, "async closure"), (25, "`nested`"), (25, "async closure"),
                (26, "`boxed`"),
            ]
            self.assertEqual(len(warnings), len(expected), result.stdout)
            for (line, label), warning in zip(expected, warnings):
                self.assertIn(f"{path}:{line}: warning[tail-await]: {label} ", warning)


if __name__ == "__main__":
    unittest.main()
