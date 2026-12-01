"""Markdown summary of a pytest JUnit report, for the job page of a GitHub Actions run.

Usage:  python tests/ci_summary.py junit.xml <OS> <Python version>  >> "$GITHUB_STEP_SUMMARY"
"""
import sys
import xml.etree.ElementTree as ET

AREAS = {
    'test_descriptors': 'Gas descriptors (N2 Pc, tables, feature vectors)',
    'test_featurization': 'Polymer graphs and dataset counts',
    'test_scaling': 'Scalers fitted on training graphs only',
    'test_model': 'Model: forward pass, late fusion, gradients, seeds',
    'test_invariance': 'Invariance to atom order and batch composition',
    'test_protocol': 'Nested LOGO: held-out gas never in the search',
    'test_pretrained': 'Pretrained model: saved predictions, Eq. 19',
    'test_reproduction': 'Reproduction: training fit and hydrocarbon predictions',
    'test_consistency': 'Shared code identical across folders',
    'test_training': 'Short training runs',
}


def main(path, os_name, python):
    stats, failures = {}, []
    for case in ET.parse(path).getroot().iter('testcase'):
        module = case.get('classname', '').split('.')[-1]
        s = stats.setdefault(module, {'n': 0, 'passed': 0, 'failed': 0, 'skipped': 0, 'time': 0.0})
        s['n'] += 1
        s['time'] += float(case.get('time', 0))
        if case.find('failure') is not None or case.find('error') is not None:
            s['failed'] += 1
            bad = case.find('failure') if case.find('failure') is not None else case.find('error')
            failures.append((module, case.get('name'), (bad.get('message') or '').splitlines()[:1]))
        elif case.find('skipped') is not None:
            s['skipped'] += 1
        else:
            s['passed'] += 1

    total = {k: sum(s[k] for s in stats.values()) for k in ('n', 'passed', 'failed', 'skipped', 'time')}
    icon = '✅' if total['failed'] == 0 else '❌'
    out = [f'### {icon} GC-MPNN tests · {os_name} · Python {python}', '',
           f"**{total['passed']} passed**, {total['failed']} failed, {total['skipped']} skipped "
           f"in {total['time']:.1f} s", '',
           '| Area | Tests | Result | Time (s) |', '| --- | ---: | --- | ---: |']
    for module in list(AREAS) + sorted(set(stats) - set(AREAS)):
        if module not in stats:
            continue
        s = stats[module]
        if s['failed']:
            result = f"❌ {s['failed']} failed"
        elif s['skipped'] == s['n']:
            result = '⏭️ skipped'
        else:
            result = '✅ passed' + (f" ({s['skipped']} skipped)" if s['skipped'] else '')
        out.append(f"| {AREAS.get(module, module)} | {s['n']} | {result} | {s['time']:.2f} |")
    if failures:
        out += ['', '**Failures**', '']
        out += [f'- `{m}::{name}`: {msg[0] if msg else ""}' for m, name, msg in failures]
    print('\n'.join(out))


if __name__ == '__main__':
    main(*sys.argv[1:4])
