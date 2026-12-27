"""Exercise the launcher without building kernels or opening any GPUs."""
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import runpy
import site
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import benchmark
import pts
import report
from workloads import CASES, GEMM, SOFTMAX, WORKLOADS, families, fixture, ratios, selected, storage, validate


def sample(card, case, impl, time=10.123):
    direct = impl == 'direct'
    row = dict(implementation=impl, case=case.key, device=card.backend, ordinal=card.ordinal,
               shape=case.output_shape, strides=case.strides(), input_shapes=case.input_shapes(),
               input_offset=case.input_offset,
               warmup=10, samples=15, iterations=50, event_us=time, event_samples_us=[time] * 15,
               wall_us=time, wall_samples_us=[time] * 15, scope='prepared-blas' if direct else 'tensor-call')
    if impl == 'torch':
        if case.op == 'matmul' and case.dtype != 'F32':
            row.update(fp16_accumulation=False, reduced_precision_reduction=case.dtype == 'BF16')
        return dict(row, framework='pytorch', input_dtype=case.torch_dtype, output_dtype=case.torch_dtype,
                    fp32_precision='ieee')
    calls = 761 if direct else 762 if impl == 'blas' else 0
    return dict(row, framework='clumsy', input_dtype=case.dtype, output_dtype=case.dtype, numerical_policy='Pytorch',
                vendor_executions=calls, vendor_matrices=calls * case.batch)


# Signal only after an independent open actually lost admission. The second
# acquisition blocks, just like a development job with CLUMSY_DEVICE_LOCK=wait.
WAITER = """
import fcntl, sys
with open(sys.argv[1], 'a+b') as f:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('blocked', flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    print('admitted')
"""


class Launcher(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        self.card = benchmark.Card('cuda', 1, 'sm_89', 'test card')

    def standalone(self):
        case = CASES['add-f32-64x64-transposed']
        card = dict(name='Test GPU', ordinal=2, backend='wgpu', api='Vulkan', shader='SPIR-V',
                    pci='0000:0a:00.0', vendor_id=0x1002, driver='test', timestamp_query=False,
                    max_workgroup_invocations=256, max_storage_binding_bytes=1 << 28)
        row = dict(case=case.key, status='verified', shape=case.output_shape, input_shapes=case.input_shapes(),
                   strides=case.strides(), wall_us=20., wall_samples_us=[20.] * 15)
        return dict(format='clumsy-bench/v1', revision='abc-dirty', debug_assertions=True, os='linux',
                    arch='x86_64', fixture='fp32-lcg-141-v1', numerical_policy='Pytorch', backends=['wgpu'],
                    clock='synchronized-wall', scope='tensor-call', warmup=10, samples=15, iterations=50,
                    cases=[f'{name}{layout}' for name in ('add-f32-64x64', 'rms_norm-f32-1024x1024')
                           for layout in ('', '-transposed')], workload=case.key, card=card, rows=[row])

    def test_explicit_runner_without_build_tools(self):
        run = self.standalone()
        executable = self.directory / 'local runner'
        executable.write_text('#!/bin/sh\nset -eu\n'
                              f'test "$1 $2 $3 $4 $5" = "--run {run["workload"]} --adapter 2 --output"\n'
                              'test "$CLUMSY_DEVICE_LOCK" = wait\n'
                              f"printf '%s' '{json.dumps(run)}' > \"$6\"\n")
        executable.chmod(0o755)
        dest = self.directory / 'results'
        command = [sys.executable, '-B', '-S', benchmark.__file__, '--runner', executable, '--adapter', '2',
                   '--workload', run['workload'], '--output', dest]
        # The child has neither site packages nor a PATH containing Cargo, Git or LLVM.
        env = dict(PATH=str(self.directory))
        subprocess.run(command, env=env, check=True)
        tree = report.composite(dest / 'results.json')
        self.assertIn('abc-dirty', tree.findtext('System/Software'))
        self.assertIn('SPIR-V', tree.findtext('System/Notes'))
        self.assertEqual(list(report.entries([tree]).values()), [('Microseconds', 20.)])
        for flag in ('--no-torch', '--portable-only', '--pts=pts', '--device=cuda:0', '--compare=cpu'):
            failed = subprocess.run([*command, flag], env=env, capture_output=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn(b'--runner', failed.stderr)

    def test_source_is_still_the_default(self):
        dest = self.directory / 'source'
        with (patch.object(sys, 'argv', ['benchmark.py', '--workload', 'softmax', '--output', str(dest)]),
              patch.dict(os.environ, {}), patch.object(benchmark, 'discover', return_value=[self.card]),
              patch.object(benchmark, 'output', side_effect=['rustc', '23.1', str(self.directory), 'abc', '']),
              patch.object(benchmark, 'plan', return_value=dict(variants=['portable'])),
              patch.object(benchmark, 'build') as build, patch.object(benchmark, 'fixture'),
              patch.object(benchmark, 'run') as run):
            (self.directory / 'lib/rustlib/src/rust/library').mkdir(parents=True)
            benchmark.main()
        self.assertEqual(build.call_args.args[:3], ([self.card], {'cuda': dict(variants=['portable'])}, [SOFTMAX]))
        self.assertEqual(run.call_args.args[2], dest / 'cuda-1.json')

    def test_standalone_accepts_only_verified_wall_pairs(self):
        run = self.standalone()
        run['shader_archives'] = dict(binary=dict(spirv=True, wgsl=False))
        run['backends'].append('hip')
        run.update(compare='hip:0', native=dict(backend='hip', ordinal=0, pci='0000:0A:00.0',
                                               driver='HIP', target='gfx1201'))
        row = run['rows'][0]
        native = dict(row, wall_us=10., wall_samples_us=[10.] * 15)
        row.update(native=native, wgpu_over_native=2.)
        result = self.directory / 'card.json'
        result.write_text(json.dumps(run))
        tree = report.composite(result)
        self.assertCountEqual(report.entries([tree]).values(), [('Microseconds', 20.), ('Microseconds', 10.),
                                                                 ('Time / native', 2.)])
        for obj, change in [(run['native'], dict(pci='0000:0b:00.0')), (run, dict(scope='prepared-blas')),
                            (run['card'], dict(vendor_id=0x10DE)), (run['card'], dict(vendor_id=None)),
                            (run['shader_archives']['binary'], dict(spirv=False)),
                            (run, dict(clock='event')), (run, dict(fixture='numpy')), (run, dict(rows=[])),
                            (run, dict(rows=[row, row])), (run, dict(error='failed')),
                            (row, dict(wgpu_over_native=.5)), (row, dict(wall_us=0.)),
                            (native, dict(clock='event')), (native, dict(input_dtype='F16')),
                            (native, dict(pci='0000:0b:00.0')), (native, dict(scope='prepared-blas')),
                            (row, dict(strides=native['input_shapes'])), (row, dict(status='eligible')),
                            (native, dict(case='add-f32-64x64')), (native, dict(status='failed')),
                            (native, dict(wall_samples_us=[float('nan')] * 15))]:
            with self.subTest(change), patch.dict(obj, change), self.assertRaises(ValueError):
                report.composite(result, run)
        row.pop('wgpu_over_native')
        row['native'] = dict(case=row['case'], status='unsupported', reason='missing image')
        self.assertEqual(list(report.entries([report.composite(result, run)]).values()), [('Microseconds', 20.)])
        run['shader_archives']['binary']['spirv'] = False
        run['rows'] = [dict(case=row['case'], status='unsupported', reason='missing shader', native=native)]
        self.assertEqual(list(report.entries([report.composite(result, run)]).values()), [('Microseconds', 10.)])

    def test_standalone_checks_the_selected_shader_and_view_families(self):
        run = self.standalone()
        case = CASES['rms_norm-f32-1024x1024-transposed']
        run.update(os='macos', arch='aarch64', workload=case.key,
                   shader_archives=dict(reduce=dict(wgsl=True), data=dict(wgsl=True)))
        run['card'].update(api='Metal', shader='WGSL')
        run['rows'][0].update(case=case.key, shape=case.output_shape, input_shapes=case.input_shapes(),
                              strides=case.strides())
        result = self.directory / 'card.json'
        result.write_text(json.dumps(run))
        self.assertEqual(list(report.entries([report.composite(result)]).values()), [('Microseconds', 20.)])
        for family in ('reduce', 'data'):
            with self.subTest(family), patch.dict(run['shader_archives'][family], spirv=True, wgsl=False):
                with self.assertRaisesRegex(ValueError, f'{family} wgsl'):
                    report.composite(result, run)

    def test_incompatible_reports_are_rejected_before_pts(self):
        run = self.standalone()
        (self.directory / 'one.json').write_text(json.dumps(run))
        for other in (dict(run, debug_assertions=False), dict(card=vars(self.card), rows=[])):
            (self.directory / 'two.json').write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, 'separately'):
                report.export('no-pts', [self.directory], self.directory)

    def handoff(self, fail):
        path = self.directory / 'card.lock'
        other = self.directory / 'other.lock'
        steps = []
        waiter = None

        def implementation(command, card, child, impl, cases, skipped):
            nonlocal waiter
            self.assertEqual(child['env']['CLUMSY_DEVICE_LOCK'], 'off')
            self.assertEqual(os.fstat(child['pass_fds'][0]).st_ino, path.stat().st_ino)
            if not steps:
                waiter = subprocess.Popen([sys.executable, '-c', WAITER, str(path)],
                                          stdout=subprocess.PIPE, text=True)
                self.assertEqual(waiter.stdout.readline().strip(), 'blocked')
                self.assertEqual(subprocess.check_output([sys.executable, '-c', WAITER, str(other)],
                                                         text=True, timeout=5).strip(), 'admitted')
            # Each invocation starts after its predecessor's teardown.
            self.assertIsNone(waiter.poll())
            with path.open('a+b') as independent, self.assertRaises(BlockingIOError):
                fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            steps.append(impl)
            if fail and impl == 'torch':
                raise subprocess.CalledProcessError(1, command)
            return [sample(card, GEMM[0] if impl in ('blas', 'direct') else SOFTMAX, impl)]

        with (patch.dict(os.environ, CLUMSY_DEVICE_LOCK_PATH=str(path)),
              patch.object(benchmark, 'version'),
              patch.object(benchmark, 'measurement', side_effect=implementation),
              patch.object(benchmark, 'reserve', wraps=benchmark.reserve) as reserve):
            try:
                plan = dict(variants=['portable', 'vendor', 'blas', 'direct', 'torch'],
                            skipped=[], python=sys.executable, blas='test-library')
                benchmark.compare(self.card, plan, self.directory, WORKLOADS['all'])
                self.assertFalse(fail)
            except subprocess.CalledProcessError:
                if not fail:
                    raise
            finally:
                if waiter:
                    try:
                        self.assertEqual(waiter.communicate(timeout=5)[0].strip(), 'admitted')
                    finally:
                        waiter.kill()
                        waiter.wait()
            reserve.assert_called_once_with(self.card)
            self.assertEqual(steps, ['portable', 'vendor', 'blas', 'direct', 'torch'])

    def test_normal_handoff(self):
        self.handoff(False)

    def test_failed_handoff(self):
        self.handoff(True)

    def test_discover_and_build_once_per_target(self):
        listing = '\n'.join([
            'DEVICE backend=cuda ordinal=0 target=sm_89 integrated=false name=Test GPU 0',
            'DEVICE backend=cuda ordinal=1 target=sm_89 integrated=false name=Test GPU 1',
            'DEVICE backend=hip ordinal=0 target=gfx1201 integrated=false name=Test GPU 2',
        ])
        with (patch.object(benchmark, 'output', return_value=listing),
              patch.object(benchmark.subprocess, 'run') as run,
              patch.object(benchmark.shutil, 'copy2'), patch.object(benchmark, 'check_image'),
              patch.object(benchmark, 'reserve', side_effect=AssertionError('build took a reservation'))):
            cards = list(benchmark.discover())
            self.assertEqual([c.selector for c in cards], ['cuda:0', 'cuda:1', 'hip:0'])
            plans = {'cuda': dict(variants=['portable', 'vendor', 'blas', 'direct']),
                     'hip': dict(variants=['portable'])}
            benchmark.build(cards, plans, WORKLOADS['all'], self.directory)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual([cmd[2] for cmd in commands[:-2]], ['cuda', 'cuda', 'amdgpu'])
        self.assertIn('binary,data,nn,reduce,ternary,unary', commands[0])
        self.assertIn('data,reduce,unary', commands[1])
        self.assertTrue(all('--locked' in cmd for cmd in commands))
        self.assertNotIn('vendor-math', commands[0])
        self.assertIn('vendor-math', commands[1])
        self.assertNotIn('--vendor-math', commands[2])
        self.assertIn('cuda,hip', commands[-2])
        self.assertIn('cublaslt', commands[-1])

    def test_elementwise_selection(self):
        cases = WORKLOADS['elementwise']
        irregular = WORKLOADS['irregular']
        self.assertEqual(len(cases), 210)
        self.assertEqual(len(irregular), 96)
        self.assertEqual(len(CASES), 262)
        self.assertEqual(set(irregular), {c for c in cases if c.shape[0] != c.shape[1]})
        self.assertEqual(len(CASES), len(WORKLOADS['all']))
        self.assertEqual(families(cases), ['binary', 'ternary', 'unary'])
        self.assertEqual(selected(cases, 'blas'), [])
        self.assertEqual(selected(cases, 'direct'), [])
        self.assertEqual({c.op for c in selected(cases, 'vendor')},
                         {'exp', 'log', 'rsqrt', 'sin', 'cos', 'tanh', 'silu', 'sigmoid', 'gelu_erf'})
        for group in ('unary', 'binary', 'ternary'):
            self.assertEqual(families(WORKLOADS[group]), [group])
            for op in {c.op for c in WORKLOADS[group]}:
                layouts = ['contiguous', 'transposed'] if group == 'unary' else ['contiguous', 'transposed', 'broadcast']
                pairs = {(shape, layout) for shape in ((63, 65), (1023, 1025)) for layout in ('contiguous', 'sliced')}
                self.assertEqual({(c.shape, c.layout) for c in cases if c.op == op},
                                 pairs | {((n, n), layout) for n in (64, 1024) for layout in layouts})

    def test_skinny_selection(self):
        cases = WORKLOADS['skinny']
        self.assertEqual(len(cases), 18)
        self.assertEqual({(c.shape, c.layout, c.dtype) for c in cases},
                         {((m, 4096, 4096), layout, dtype) for m in (1, 8, 32)
                          for layout in ('contiguous', 'transposed') for dtype in ('F32', 'F16', 'BF16')})
        self.assertEqual(set(cases), {c for c in WORKLOADS['gemm'] if c.shape[0] in (1, 8, 32)})
        self.assertEqual(families(cases), ['nn'])
        self.assertEqual(selected(cases, 'vendor'), [])
        for impl in ('portable', 'blas', 'direct', 'torch'):
            self.assertEqual(selected(cases, impl), cases)
            for case in cases:
                self.assertEqual(validate(vars(self.card), sample(self.card, case, impl)), case)

    def test_batched_selection(self):
        cases = WORKLOADS['batched']
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({c.description for c in cases}), 12)
        self.assertEqual(set(cases), {c for c in GEMM if c.batch > 1})
        self.assertEqual(families(cases), ['nn'])
        self.assertEqual(selected(cases, 'vendor'), [])
        self.assertEqual({(c.broadcast_rhs, c.layout, c.dtype) for c in cases},
                         {(shared, layout, dtype) for shared in (False, True)
                          for layout in ('contiguous', 'transposed') for dtype in ('F32', 'F16', 'BF16')})
        for case in cases:
            self.assertEqual(case.input_shapes(), {'input': [16, 128, 64], 'rhs': [1 if case.broadcast_rhs else 16, 64, 128]})
            self.assertEqual(case.output_shape, [16, 128, 128])
            rhs = [8192, 1, 64] if case.layout == 'transposed' else [8192, 128, 1]
            self.assertEqual(case.strides(), {'input': [8192, 64, 1], 'rhs': rhs})
            for impl in ('portable', 'blas', 'direct', 'torch'):
                self.assertEqual(validate(vars(self.card), sample(self.card, case, impl)), case)

    def test_reduced_selection(self):
        cases = WORKLOADS['reduced']
        self.assertEqual(len(cases), 32)
        self.assertEqual(set(cases), {c for c in CASES.values() if c.dtype != 'F32'})
        self.assertEqual(families(cases), ['data', 'nn', 'reduce'])
        self.assertEqual(families([CASES['softmax-bf16-4096x4096']]), ['data', 'reduce'])
        norms = {replace(c, dtype='BF16') for c in WORKLOADS['tensor']
                 if c.dtype == 'F32' and c.op in ('softmax', 'rms_norm')}
        products = {replace(c, dtype=d) for c in GEMM if c.dtype == 'F32' for d in ('F16', 'BF16')}
        self.assertEqual(set(cases), norms | products)
        for impl, expected in [('portable', set(cases)), ('torch', set(cases)), ('vendor', norms),
                               ('blas', products), ('direct', products)]:
            self.assertEqual(set(selected(cases, impl)), expected)
            for case in expected:
                row = sample(self.card, case, impl)
                self.assertEqual(validate(vars(self.card), row), case)
                for field in ('input_dtype', 'output_dtype'):
                    with self.assertRaises(ValueError):
                        validate(vars(self.card), dict(row, **{field: 'torch.float32' if impl == 'torch' else 'F32'}))
                if impl == 'torch' and case.op == 'matmul':
                    for flag in ('fp16_accumulation', 'reduced_precision_reduction'):
                        with self.assertRaises(ValueError):
                            validate(vars(self.card), dict(row, **{flag: not row[flag]}))

    def test_reduced_fixtures(self):
        import numpy as np

        # Halfway between two BF16 values: round to even on both sides of zero.
        ties = np.array([1 + 1/256, 1 + 3/256, -1 - 1/256, -1 - 3/256], dtype=np.float32)
        np.testing.assert_array_equal(storage(ties, 'BF16'), [0x3f80, 0x3f82, 0xbf80, 0xbf82])
        # Keep M, including the single-row decode layout, but shrink the weight matrix.
        cases = [replace(c, shape=(c.shape[0], 13, 9) if c.op == 'matmul' else (7, 13))
                 for c in WORKLOADS['reduced']]
        fixture(self.directory, cases)
        folder = self.directory / 'portable'
        records = json.loads((folder / 'manifest.json').read_text())['cases']
        self.assertEqual([r['name'] for r in records], [c.key for c in cases])
        for case, record in zip(cases, records):
            bf16 = case.dtype == 'BF16'
            self.assertEqual(record.get('bf16_bits', False), bf16)
            self.assertEqual(record['rtol'], 1/64 if bf16 else 1/512)
            self.assertEqual(record['atol'], {'matmul': 2e-4, 'softmax': 1e-7, 'rms_norm': 1e-6}[case.op])

            def load(path, name=None):
                a = np.load(folder / path)
                self.assertEqual(a.dtype, np.uint16 if bf16 else np.float16)
                if name == 'rhs' and record.get('transpose_rhs'):
                    a = a.swapaxes(-2, -1)
                if name:
                    self.assertEqual([s // a.itemsize for s in a.strides], case.strides()[name])
                if bf16:
                    a = (a.astype(np.uint32) << 16).view(np.float32)
                return a.astype(np.float64)

            values = {k: load(path, k) for k, path in record['inputs'].items()}
            self.assertEqual({k: list(v.shape) for k, v in values.items()}, case.input_shapes())
            x = values['input']
            if case.op == 'matmul':
                reference = x @ values['rhs']
            elif case.op == 'softmax':
                reference = np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)
            else:
                reference = x * values['weight'] / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + record['eps'])
            stored = load(record['expected']['cpu'])
            if bf16:
                np.testing.assert_allclose(stored, reference, rtol=1/256)
            else:
                # Subnormal FP16 values have fixed spacing, not fixed relative precision.
                np.testing.assert_array_equal(stored, reference.astype(np.float16))

    def test_batched_fixtures(self):
        import numpy as np

        cases = [replace(c, shape=(5, 7, 11)) for c in WORKLOADS['batched'] if c.dtype == 'F32']
        fixture(self.directory, cases)
        folder = self.directory / 'blas'
        records = {r['name']: r for r in json.loads((folder / 'manifest.json').read_text())['cases']}
        self.assertEqual(records.keys(), {c.key for c in cases})
        for case in cases:
            record = records[case.key]
            a = np.load(folder / record['inputs']['input'])
            b = np.load(folder / record['inputs']['rhs'])
            self.assertTrue(b.flags.c_contiguous)
            self.assertFalse(np.array_equal(a[0], a[1]))
            if record.get('transpose_rhs'):
                b = b.swapaxes(-2, -1)
            self.assertEqual(list(b.shape), case.input_shapes()['rhs'])
            self.assertEqual([s // b.itemsize for s in b.strides], case.strides()['rhs'])
            if not case.broadcast_rhs:
                self.assertFalse(np.array_equal(b[0], b[1]))
            expected = np.stack([x.astype(np.float64) @ b[0 if case.broadcast_rhs else i]
                                 for i, x in enumerate(a)]).astype(np.float32)
            np.testing.assert_array_equal(np.load(folder / record['expected']['cpu']), expected)
            if case.layout == 'transposed':
                dense = records[replace(case, layout='contiguous').key]['inputs']
                np.testing.assert_array_equal(a, np.load(folder / dense['input']))
                np.testing.assert_array_equal(b, np.load(folder / dense['rhs']))

    def test_elementwise_inputs(self):
        import numpy as np

        cases = [case for case in WORKLOADS['elementwise'] if case.shape == (64, 64)]
        fixture(self.directory, cases)
        folder = self.directory / 'portable'
        records = json.loads((folder / 'manifest.json').read_text())['cases']
        self.assertEqual([r['name'] for r in records], [c.key for c in cases])
        for case, record in zip(cases, records):
            inputs = {key: np.load(folder / path) for key, path in record['inputs'].items()}
            self.assertEqual({k: list(v.shape) for k, v in inputs.items()}, case.input_shapes())
            self.assertEqual({k: [s // v.itemsize for s in v.strides] for k, v in inputs.items()}, case.strides())
            if case.layout == 'broadcast':
                self.assertEqual(inputs['input'].shape, (64, 64))
                self.assertTrue(all(v.shape == (64,) for k, v in inputs.items() if k != 'input'))
            if case.op == 'where':
                self.assertEqual(inputs['mask'].dtype, np.uint8)
                self.assertEqual(set(np.unique(inputs['mask'])), {0, 1})
            if case.op in ('where', 'minimum', 'maximum', 'clamp'):
                self.assertEqual((record['atol'], record['rtol']), (0, 0))

    def test_irregular_views(self):
        import numpy as np

        cases = [c for c in WORKLOADS['irregular'] if c.shape == (63, 65)]
        fixture(self.directory, cases)
        folder = self.directory / 'portable'
        records = {r['name']: r for r in json.loads((folder / 'manifest.json').read_text())['cases']}
        for case in cases:
            if case.layout != 'sliced':
                continue
            sliced = records[case.key]
            dense = records[case.key.removesuffix('-sliced')]
            self.assertEqual(sliced['input_columns'], [1, 65])
            for name, path in sliced['inputs'].items():
                value = np.load(folder / path)
                if name == 'input':
                    self.assertTrue(np.isnan(value[:, 0]).all())
                    value = value[:, 1:]
                    self.assertFalse(value.flags.c_contiguous)
                self.assertEqual([s // value.itemsize for s in value.strides], case.strides()[name])
                np.testing.assert_array_equal(value, np.load(folder / dense['inputs'][name]))
            np.testing.assert_array_equal(np.load(folder / sliced['expected']['cpu']),
                                          np.load(folder / dense['expected']['cpu']))

        case = CASES['exp-f32-63x65-sliced']
        for impl in ('portable', 'vendor', 'torch'):
            row = sample(self.card, case, impl)
            self.assertEqual(validate(vars(self.card), row), case)
            for change in (dict(input_offset=0), dict(strides={'input': [65, 1]})):
                with self.assertRaises(ValueError):
                    validate(vars(self.card), dict(row, **change))

    def test_gemm_routes(self):
        rows = [sample(self.card, GEMM[1], impl) for impl in ('portable', 'blas', 'direct', 'torch')]
        for row in rows:
            self.assertEqual(validate(vars(self.card), row), GEMM[1])
        self.assertEqual(list(ratios(rows)), [(rows[0], 1.), (rows[1], 1.)])
        for change in [dict(ordinal=0), dict(strides=GEMM[0].strides()), dict(vendor_executions=750),
                       dict(event_us=42), dict(wall_samples_us=[]), dict(numerical_policy='Fast')]:
            with self.assertRaises(ValueError):
                validate(vars(self.card), dict(rows[1], **change))
        custom = 'PYTORCH_BENCH ' + json.dumps(dict(rows[1], vendor_executions=0, vendor_matrices=0))
        skipped = []
        with patch.object(benchmark, 'output', return_value=custom):
            self.assertEqual(benchmark.measurement([], self.card, {}, 'blas', [GEMM[1]], skipped), [])
            self.assertIn('fallback', skipped[0])
            with self.assertRaises(ValueError):
                benchmark.measurement([], self.card, {}, 'blas', GEMM, [])

    def test_batched_routes(self):
        case = WORKLOADS['batched'][0]
        row = sample(self.card, case, 'blas')
        # The same product count can come from one strided call or 16 single calls.
        singles = dict(row, vendor_executions=762 * case.batch)
        self.assertEqual(validate(vars(self.card), singles), case)
        for change in (dict(vendor_matrices=762), dict(vendor_matrices=762 * case.batch - 1),
                       dict(vendor_executions=0), dict(shape=case.output_shape[1:]),
                       dict(input_shapes=replace(case, broadcast_rhs=True).input_shapes())):
            with self.assertRaises(ValueError):
                validate(vars(self.card), dict(row, **change))
        direct = sample(self.card, case, 'direct')
        with self.assertRaises(ValueError):
            validate(vars(self.card), dict(direct, vendor_executions=761 * case.batch))

    def test_missing_optional_dependencies_on_one_backend(self):
        args = SimpleNamespace(portable_only=False, torch_cuda='cuda-python', torch_hip='hip-python', no_torch=False)
        for backend in ('cuda', 'hip'):
            other = 'hip' if backend == 'cuda' else 'cuda'
            with (patch.object(benchmark, 'version', return_value='SDK'),
                  patch.object(benchmark, 'torch_version', return_value='torch ' + other) as probe,
                  patch.object(benchmark.shutil, 'which', side_effect=lambda name: name),
                  patch.object(benchmark, 'vendor_bitcode', return_value=self.directory / 'missing'),
                  patch.dict(os.environ, CUDA_HOME=str(self.directory),
                             CLUMSY_HIPBLASLT_LIBRARY=str(self.directory / 'missing.so'))):
                plan = benchmark.plan(backend, args, WORKLOADS['all'])
            probe.assert_called_once_with(backend + '-python')
            self.assertEqual(plan['variants'], ['portable'])
            self.assertEqual(len(plan['skipped']), 3)
            self.assertEqual(benchmark.host_features({backend: plan}), {'native': backend})

    def test_blaslt_sdk_layouts(self):
        # No real SDK needed: the probe checks for the header and resolves Matmul, never calls it.
        first, second = self.directory / 'header sdk', self.directory / 'runtime sdk'
        header = first / 'targets/x86_64-linux/include/cublasLt.h'
        header.parent.mkdir(parents=True)
        header.touch()
        (second / 'lib64').mkdir(parents=True)
        with patch.dict(os.environ, CUDA_HOME=str(first), CUDA_PATH=str(second),
                        ROCM_HOME=str(first), ROCM_PATH=str(second)):
            for backend, name, symbol in [('cuda', 'libcublasLt.so.12', 'cublasLtMatmul'),
                                          ('hip', 'libhipblaslt.so.1', 'hipblasLtMatmul')]:
                os.environ.pop(f'CLUMSY_{benchmark.LT[backend].upper()}_LIBRARY', None)
                (first / name).write_bytes(b'broken candidate before the working one')
                library = second / 'lib64' / name
                subprocess.run(['cc', '-shared', '-fPIC', '-o', library, '-x', 'c', '-'],
                               input=f'void {symbol}(void) {{}}', text=True, check=True)
                self.assertEqual(benchmark.blas_library(backend), str(library))

    def test_broken_blaslt_override(self):
        args = SimpleNamespace(portable_only=False, torch_hip=sys.executable, no_torch=True)
        broken = self.directory / 'broken.so'
        dependency = self.directory / 'dependency.so'
        subprocess.run(['cc', '-shared', '-o', dependency, '-x', 'c', '-'], input=b'', check=True)
        subprocess.run(['cc', '-shared', '-o', broken, '-Wl,--no-as-needed', dependency], check=True)
        dependency.unlink()
        with (patch.object(benchmark, 'version', return_value='SDK'),
              patch.dict(os.environ, CLUMSY_HIPBLASLT_LIBRARY=str(broken))):
            with self.assertRaisesRegex(RuntimeError, 'dependency.so'):
                benchmark.plan('hip', args, GEMM)
            os.environ['CLUMSY_HIPBLASLT_LIBRARY'] = 'libc.so.6'
            with self.assertRaisesRegex(RuntimeError, 'hipblasLtMatmul'):
                benchmark.plan('hip', args, GEMM)

    def test_missing_and_broken_pytorch(self):
        # -S excludes the machine's installed packages. Only our fixtures are visible.
        python = self.directory / 'python'
        python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" -B -S "$@"\n')
        python.chmod(0o755)
        args = SimpleNamespace(portable_only=True, torch_cuda=str(python), no_torch=False)
        with (patch.dict(os.environ, TEST_PYTHON=sys.executable, PYTHONPATH=str(self.directory)),
              patch.object(benchmark, 'version', return_value='SDK')):
            (self.directory / 'numpy.py').touch()
            plan = benchmark.plan('cuda', args, [SOFTMAX])
            self.assertEqual(plan['variants'], ['portable'])
            self.assertIn('PyTorch', plan['skipped'][0])
            (self.directory / 'torch.py').write_text('import missing_torch_dependency\n')
            with self.assertRaises(subprocess.CalledProcessError):
                benchmark.plan('cuda', args, [SOFTMAX])

    @unittest.skipUnless(os.getenv('CLUMSY_TEST_PARITY'), 'set CLUMSY_TEST_PARITY to the built pytorch_parity example')
    def test_matmul_timing_accepts_matrices_and_one_batch_axis(self):
        tools = benchmark.ROOT / 'tools'
        generator = runpy.run_path(str(tools / 'generate-pytorch-parity.py'))
        cases = []

        def add(case, inputs):
            def save(key, value):
                return generator['save'](self.directory, f"{case['name']}-{key}.npy", value)

            files = {key: save(key, value) for key, value in inputs.items()}
            expected = save('expected', generator['forward'](case, inputs))
            cases.append(dict(case, inputs=files, expected={'cpu': expected}))

        timed = {'matmul_fortran', 'matmul_batched', 'softmax_random_2x3x33'}
        for case, inputs in generator['cases'](19):
            if case['name'] in timed:
                add(case, inputs)
            if case['name'] == 'matmul_batched':
                add(dict(case, name='rank_four'), {k: v.unsqueeze(0) for k, v in inputs.items()})
                for key in ('input', 'rhs'):
                    add(dict(case, name=f'matrix_{key}'), {**inputs, key: inputs[key][0]})
        manifest = dict(version=1, provenance={}, cases=cases)
        (self.directory / 'manifest.json').write_text(json.dumps(manifest))
        rust = [os.environ['CLUMSY_TEST_PARITY'], self.directory]
        parity = subprocess.check_output([*rust, '--case', 'matmul_batched'], text=True)
        self.assertIn('PASS case=matmul_batched ', parity)
        for timer in [[*rust, '--bench'], [sys.executable, tools / 'benchmark-pytorch-parity.py', self.directory]]:
            command = [*timer, '--device', 'cpu', '--warmup', '0', '--samples', '1', '--iterations', '1']
            output = subprocess.check_output(command, text=True)
            rows = [json.loads(line.split(' ', 1)[1])['case'] for line in output.splitlines()
                    if line.startswith('PYTORCH_BENCH ')]
            self.assertCountEqual(rows, timed)
            result = subprocess.run([*command, '--case', 'matrix_rhs'], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('no benchmark cases selected', result.stderr)

    @unittest.skipUnless(os.getenv('CLUMSY_TEST_PARITY'), 'set CLUMSY_TEST_PARITY to the built pytorch_parity example')
    def test_batched_timers(self):
        cases = [replace(c, shape=(5, 7, 11)) for c in WORKLOADS['batched']]
        fixture(self.directory, cases)
        folder = self.directory / 'portable'
        for timer in ([os.environ['CLUMSY_TEST_PARITY'], folder, '--bench'],
                      [sys.executable, benchmark.ROOT / 'tools/benchmark-pytorch-parity.py', folder]):
            command = [*timer, '--device', 'cpu', '--warmup', '0', '--samples', '1', '--iterations', '1']
            rows = [json.loads(line.removeprefix('PYTORCH_BENCH '))
                    for line in subprocess.check_output(command, text=True).splitlines()
                    if line.startswith('PYTORCH_BENCH ')]
            self.assertEqual([r['case'] for r in rows], [c.key for c in cases])
            for row, case in zip(rows, cases):
                self.assertEqual(row['input_shapes'], case.input_shapes())
                self.assertEqual(row['strides'], case.strides())
                self.assertEqual(row['shape'], case.output_shape)
                dtype = case.torch_dtype if row['framework'] == 'pytorch' else case.dtype
                self.assertEqual((row['input_dtype'], row['output_dtype']), (dtype, dtype))

    @unittest.skipUnless(os.getenv('CLUMSY_TEST_PTS'), 'set CLUMSY_TEST_PTS for offline PTS integration')
    def test_suite_invokes_runner_and_preserves_equal_medians(self):
        directory = self.directory
        native = directory / 'native'
        check_site = '"$CLUMSY_PYTHON" -c \'import site; print(site.getusersitepackages())\' > "$CLUMSY_PTS_JOB.site"\n'
        native.write_text('#!/bin/sh\n' + check_site + ''.join(
            f"echo 'PYTORCH_BENCH {json.dumps(sample(self.card, case, 'portable'))}'\n"
            for case in CASES.values()))
        native.chmod(0o755)
        dest = directory / 'cuda-1.json'
        job = dict(card=vars(self.card), workload='all', metadata={}, plan=dict(variants=['portable'], skipped=[]))
        with patch.dict(os.environ, CLUMSY_DEVICE_LOCK_PATH=str(directory / 'test.lock')):
            pts.execute(os.environ['CLUMSY_TEST_PTS'], job, directory, dest)
        self.assertEqual((directory / 'cuda-1.job.site').read_text().strip(), site.getusersitepackages())
        self.assertEqual(len(json.loads(dest.read_text())['rows']), len(CASES))

    @unittest.skipUnless(os.getenv('CLUMSY_TEST_PTS'), 'set CLUMSY_TEST_PTS for offline PTS integration')
    def test_merge_separate_cards(self):
        directories = []
        cards = [self.card, benchmark.Card('hip', 0, 'gfx1201', 'test card')]
        for card in cards:
            folder = self.directory / card.backend
            folder.mkdir()
            directories.append(folder)
            rows = [sample(card, case, impl, 10. if impl == 'torch' else 8.125 + card.ordinal)
                    for case in GEMM if case.shape[0] in (1, 1024) or case.batch > 1
                    for impl in ['portable', 'blas', 'direct', 'torch']]
            rows.extend(sample(card, case, 'portable') for case in (SOFTMAX, CASES['softmax-bf16-4096x4096']))
            rows.extend(sample(card, CASES[key], impl) for impl in ('portable', 'torch')
                        for key in ('add-f32-64x64', 'add-f32-64x64-transposed', 'add-f32-64x64-broadcast',
                                    'add-f32-63x65', 'add-f32-63x65-sliced',
                                    'add-f32-1024x1024-broadcast', 'where-f32-64x64-broadcast', 'gelu_erf-f32-64x64'))
            for row, ratio in ratios(rows):
                row['time_ratio'] = ratio
            result = dict(card=vars(card), rows=rows, machine='test', kernel='test', compiler='test',
                          revision='test', profile='test', dirty=True, driver='test', sdk='test',
                          torch='test', skipped=[])
            (folder / 'test.json').write_text(json.dumps(result))
        report.export(os.environ['CLUMSY_TEST_PTS'], directories, self.directory)
        graphs = ET.parse(self.directory / 'composite.xml').findall('Result')
        self.assertEqual(len(graphs), 90)
        for graph in graphs:
            key = graph.findtext('Arguments')
            entries = graph.findall('Data/Entry')
            if key.startswith('matmul'):
                count = {'tensor': 6, 'prepared': 2, 'ratio': 4}[key.split('-')[-1]]
            else:
                count = 2 if key.startswith('softmax') or key.endswith('-ratio') else 4
            self.assertEqual(len(entries), count)
            chart = (self.directory / f'{key}.svg').read_text()
            self.assertIn(graph.findtext('Title'), chart)
            self.assertIn(graph.findtext('Description'), chart)


if __name__ == '__main__':
    unittest.main()
