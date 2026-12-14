"""Recheck a complete CPU Li report against its fixture using exact rationals.

Recompute both application and strict checks, and exit according to the selected
policy. Historical reports without a schema retain their original strict meaning.
Run with ordinary Python (not -O): assertions validate the report contract.
"""
import argparse
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path


def value(pair):
    coefficient, scale = pair
    assert isinstance(coefficient, str) and isinstance(scale, int)
    return Fraction(int(coefficient)) * Fraction(10) ** (-scale)


def approximate(number):
    if number == 0:
        return '0'
    with localcontext() as context:
        context.prec = 24
        return format(Decimal(number.numerator) / Decimal(number.denominator), '.16e')


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('log', type=Path)
parser.add_argument('fixture', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
reports = []
for line in args.log.read_text().splitlines():
    before, marker, payload = line.partition('DECIMAL_LI_NATIVE_RESULT ')
    if marker:
        reports.append(json.loads(payload))
assert len(reports) == 1, f'expected exactly one completed report, found {len(reports)}'
report = reports[0]
fixture = json.loads(args.fixture.read_text())
schema = report.get('schema', 1)
assert schema in (1, 2), f'unsupported report schema {schema}'
policy = report['accuracy_policy'] if schema == 2 else 'strict'
assert policy in ('application', 'strict'), f'unsupported accuracy policy {policy}'
order = fixture['order']
assert report['backend'] == 'cpu'
assert report['bits'] in (128, 512)
assert fixture['precision'] == {128: 28, 512: 144}[report['bits']]
assert report['order'] == order and report['complete'] is True
assert fixture['rounding'] == 'HalfEven'
assert value(fixture['center']) == 1
assert [value(pair) for pair in fixture['seed']] == [Fraction(1)] + [Fraction(0)] * (order - 1)
assert fixture['relative_scale'] == fixture['precision'] - 8
digits = {'application': fixture['precision'] // 2, 'strict': fixture['relative_scale']}
gates = {name: Fraction(1, 10 ** count) for name, count in digits.items()}
assert Fraction(report['relative_error_gate']) == gates[policy]
assert len(fixture['log_xi_coefficients']) == order + 2
assert len(fixture['li_coefficients']) == order
derivative = f'li{order}_center_derivative'
expected_groups = {
    'log_xi_coefficients': fixture['log_xi_coefficients'][:order + 1],
    'detached_log_xi_coefficients': fixture['log_xi_coefficients'][:order + 1],
    'li_coefficients': fixture['li_coefficients'],
    'detached_li_coefficients': fixture['li_coefficients'],
    'xi_at_one': [fixture['xi_at_one']],
    derivative: [fixture[derivative]],
}
assert set(report['values']) == set(expected_groups)
groups = {}
failed_checks = {'application': [], 'strict': []}
comparisons = 0
application_comparisons = 0
application_groups = {'li_coefficients', 'detached_li_coefficients', 'xi_at_one', derivative}
for name, expected_pairs in expected_groups.items():
    actual_pairs = report['values'][name]
    assert len(actual_pairs) == len(expected_pairs), name
    errors = []
    failures = {'application': [], 'strict': []}
    application = name in application_groups
    for index, (actual_pair, expected_pair) in enumerate(zip(actual_pairs, expected_pairs)):
        actual, expected = value(actual_pair), value(expected_pair)
        assert expected != 0
        error = abs(actual - expected) / abs(expected)
        errors.append(error)
        comparisons += 1
        application_comparisons += int(application)
        label = name if name in ('xi_at_one', derivative) else f'{name}[{index}]'
        for mode in ('application', 'strict'):
            if (mode == 'strict' or application) and error > gates[mode]:
                failures[mode].append(index)
                failed_checks[mode].append(label)
    maximum = max(errors)
    groups[name] = {
        'comparisons': len(errors),
        'role': 'application' if application else 'intermediate',
        'passed': not failures[policy] if policy == 'strict' or application else None,
        'failing_indices': failures[policy],
        'strict_failing_indices': failures['strict'],
        'maximum_relative_error_approx': approximate(maximum),
        'maximum_relative_error_exact': [str(maximum.numerator), str(maximum.denominator)],
    }
assert comparisons == report['comparisons'] == 4 * order + 4
assert application_comparisons == 2 * order + 2
counts = {'application': application_comparisons, 'strict': comparisons}


def verify_classification(result, mode):
    reported_failures = [failure.split(': relative error=', 1)[0] for failure in result['failures']]
    assert len(reported_failures) == len(failed_checks[mode])
    assert sorted(reported_failures) == sorted(failed_checks[mode]), f'{mode} native/exact failure classification differs'
    assert result['passed'] == (not failed_checks[mode])
    assert Fraction(result['relative_error_gate']) == gates[mode]


verify_classification(report, policy)
if schema == 2:
    assert report['acceptance_comparisons'] == counts[policy]
    for mode in ('application', 'strict'):
        verify_classification(report[mode], mode)
        assert report[mode]['required_digits'] == digits[mode]
        assert report[mode]['comparisons'] == counts[mode]
for name in ('log_xi_coefficients', 'li_coefficients'):
    assert [value(x) for x in report['values'][name]] == [value(x) for x in report['values']['detached_' + name]]
assert all(value(pair) > 0 for pair in report['values']['li_coefficients'])
assert value(report['values'][derivative][0]) != 0
result = {
    'schema': 2,
    'source_report_schema': schema,
    'accuracy_policy': policy,
    'method': 'Python fractions.Fraction over exact integer coefficient/scale pairs',
    'fixture': str(args.fixture),
    'bits': report['bits'],
    'order': order,
    'comparisons': comparisons,
    'acceptance_comparisons': counts[policy],
    'relative_error_gate': report['relative_error_gate'],
    'passed': not failed_checks[policy],
    'failed_comparisons': len(failed_checks[policy]),
    'application': {'required_digits': digits['application'], 'comparisons': application_comparisons,
                    'passed': not failed_checks['application'], 'failures': failed_checks['application']},
    'strict': {'required_digits': digits['strict'], 'comparisons': comparisons,
               'passed': not failed_checks['strict'], 'failures': failed_checks['strict']},
    'rust_checker_classification_agrees': True,
    'recorded_detached_values_equal': True,
    'groups': groups,
    'seconds': report['seconds'],
}
args.output.write_text(json.dumps(result, indent=2) + '\n')
for group in groups.values():
    del group['maximum_relative_error_exact']
print(json.dumps(result, indent=2))
raise SystemExit(0 if result['passed'] else 1)
