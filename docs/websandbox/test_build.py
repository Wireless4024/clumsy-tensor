"""Check the book's Cargo selection and cache without rebuilding the libraries."""

import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import build


class BookBuild(unittest.TestCase):
    def setUp(self):
        target = build.ROOT / 'target'
        target.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=target)))

    def test_book_workspace_keeps_the_locked_units(self):
        preset = tomllib.loads(build.PRESET.read_text())
        original = build.unit_graph(build.ROOT, preset, os.environ)
        files = build.bake_inputs(preset, build.package_roots(original))
        view = build.book_workspace(self.root / 'workspace', files)
        projected = build.unit_graph(view, preset, os.environ)
        # The manifest roots move; dependency edges, features and targets must not.
        normalized = json.dumps(projected).replace(str(view), str(build.ROOT))
        self.assertEqual(json.loads(normalized), original)

    def test_bake_environment(self):
        stage = self.root / 'stage'
        stage.mkdir()
        with patch.dict(os.environ, CLUMSY_CONFIG_SET='clumsy.math.policy=Approx'):
            env, _ = build.bake_environment(stage)
            self.assertNotIn('CLUMSY_CONFIG_SET', env)

        # Use Cargo's real ancestor lookup, including both supported [env] forms.
        config = self.root / '.cargo/config.toml'
        config.parent.mkdir()
        for key, value in {
            'CLUMSY_CONFIG': '{ value = "policy.json5", relative = true }',
            'CLUMSY_CONFIG_SET': '"clumsy.math.policy=Approx"',
            'CLUMSY_CONFIG_GENERATE': '{ value = "catalog", relative = true, force = true }',
        }.items():
            with self.subTest(key=key):
                config.write_text(f'[env]\n{key} = {value}\n')
                with self.assertRaisesRegex(SystemExit, key):
                    build.bake_environment(stage)

    def test_inherited_release_profile_invalidates_bake(self):
        stage = self.root / 'stage'
        stage.mkdir()
        config = self.root / '.cargo/config.toml'
        config.parent.mkdir()

        def key(value):
            config.write_text(f'[profile.release]\ndebug-assertions = {value}\n')
            _, settings = build.bake_environment(stage)
            return build.bake_key([], settings)

        self.assertNotEqual(key('false'), key('true'))

    def test_bake_inputs(self):
        preset = self.root / 'docs/clumsy.toml'
        packages = [self.root / 'app', self.root / 'dep']
        for path in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml',
                     'NOTICE.md', 'LICENSE-MIT', 'docs/clumsy.toml', 'docs/build.py', 'app/src/lib.rs',
                     'dep/src/lib.rs', 'dep/build.rs', 'dep/llvm/code.ll', 'dep/Cargo.toml'):
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        self.enterContext(patch.multiple(build, ROOT=self.root, PRESET=preset))

        def key():
            inputs = build.bake_inputs(tomllib.loads(preset.read_text()), packages)
            return build.bake_key(inputs, {})

        original = key()
        (self.root / 'docs/chapter.md').write_text('Revised prose')
        self.assertEqual(key(), original)
        with patch.object(build, 'RELEASE', 'different'):
            self.assertNotEqual(key(), original)
        with patch.dict(build.SHA256, {build.HOST: 'different'}):
            self.assertNotEqual(key(), original)
        for path in ('Cargo.lock', 'app/src/lib.rs', 'dep/src/lib.rs', 'dep/Cargo.toml',
                     'dep/build.rs', 'dep/llvm/code.ll', 'rust-toolchain.toml',
                     'LICENSE-MIT', 'docs/clumsy.toml', 'docs/build.py'):
            with self.subTest(path=path):
                file = self.root / path
                file.write_text('features = ["changed"]')
                self.assertNotEqual(key(), original)
                file.write_text('')

    def test_corrupt_cached_release_is_not_executed(self):
        self.enterContext(patch.object(build, 'CACHE', self.root))
        archive = self.root / build.RELEASE / build.BROWSER
        archive.parent.mkdir()
        archive.write_bytes(b'not the pinned kit')
        with self.assertRaisesRegex(SystemExit, 'SHA-256 mismatch'):
            build.archive(build.BROWSER, self.root)


if __name__ == '__main__':
    unittest.main()
