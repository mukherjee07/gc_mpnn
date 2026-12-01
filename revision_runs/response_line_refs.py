"""Page and line references for the response to the referees.

Reads the .aux of the revised manuscript (built with lineno and the rl:<key>:s / rl:<key>:e
line labels) and prints, for each cited passage, its page(s) and line range, plus the page of
every figure and table. Rerun after any change to the manuscript, then update the
"(page X, lines Y-Z)" references in the response doc.

With this template, lineno writes each \\linelabel one line too early (the label holds the
number of the line before the one it sits on). The script therefore checks every label against
the printed line numbers in the PDF (pdftotext -layout), picks the offset that matches, and
lists any label that still does not match.

Usage: python response_line_refs.py --aux main.aux --tex main.tex --pdf main.pdf [--out refs.tsv]
"""
import argparse, re, subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--aux', required=True)
ap.add_argument('--tex', required=True)
ap.add_argument('--pdf', required=True)
ap.add_argument('--out')
a = ap.parse_args()

aux = open(a.aux).read()
lab = {}
for m in re.finditer(r'\\newlabel\{(rl:[^}]+):([se])\}\{\{\\getpagewiselinenumber \{(\d+)\}\}\{(\d+)\}', aux):
    lab.setdefault(m.group(1), {})[m.group(2)] = (int(m.group(3)), int(m.group(4)))


def plain(s):
    s = re.sub(r'\\linelabel\{[^}]*\}', ' ', s)
    s = re.sub(r'\\(cite|ref|label|Krish)\{[^}]*\}', ' ', s)
    s = re.sub(r'\$[^$]*\$', ' ', s)
    s = re.sub(r'\\[A-Za-z]+', ' ', s)
    return re.findall(r'[A-Za-z]{4,}', s)


# words next to each label in the source
tex = open(a.tex).read()
near = {}
for m in re.finditer(r'\\linelabel\{(rl:[^}]+):([se])\}', tex):
    before = plain(tex[max(0, m.start() - 80):m.start()])[-2:]
    after = plain(tex[m.end():m.end() + 80])[:2]
    near[(m.group(1), m.group(2))] = before + after

# printed line numbers in the PDF (two columns: number at the start or at the end of a row)
txt = subprocess.run(['pdftotext', '-layout', a.pdf, '-'], capture_output=True, text=True).stdout
printed = {}
for ln in txt.split('\n'):
    m = re.match(r'^\s*(\d{1,4})\s{2,}(\S.*)$', ln)
    if m:
        printed.setdefault(int(m.group(1)), '')
        printed[int(m.group(1))] += ' ' + re.split(r'\s{4,}', m.group(2))[0]
    m2 = re.search(r'(?:^|\s{3,})(\S[^\n]*?)\s+(\d{1,4})\s*$', ln)
    if m2 and not (m and m2.group(1).startswith(m.group(2)[:10])):
        printed.setdefault(int(m2.group(2)), '')
        printed[int(m2.group(2))] += ' ' + m2.group(1)


def ok(n, words):
    line = ' '.join(printed.get(k, '') for k in (n,))
    return any(w in line for w in words)


score = {off: sum(ok(lab[k][se][0] + off, near[(k, se)]) for k in lab for se in 'se') for off in (0, 1)}
off = max(score, key=score.get)
bad = [f'{k}:{se}' for k in lab for se in 'se' if not ok(lab[k][se][0] + off, near[(k, se)])]

rows = []
for k, v in lab.items():
    (l0, p0), (l1, p1) = v['s'], v['e']
    l0, l1 = l0 + off, l1 + off
    page = f'page {p0}' if p0 == p1 else f'pages {p0}–{p1}'
    lines = f'line {l0}' if l0 == l1 else f'lines {l0}–{l1}'
    rows.append((k[3:], l0, f'{page}, {lines}'))
rows.sort(key=lambda r: r[1])
floats = [(m.group(1), m.group(2), int(m.group(3))) for m in
          re.finditer(r'\\newlabel\{((?:fgr|tab|tbl):[^}]+)\}\{\{([^}]*)\}\{(\d+)\}', aux)]
out = [f'# line offset applied: +{off} (labels matching the PDF: {score})']
if bad:
    out.append('# CHECK BY HAND (label words not found on the printed line): ' + ', '.join(bad))
out += [f'{k}\t{ref}' for k, _, ref in rows]
out += [f'{k}\t{"Fig." if k.startswith("fgr") else "Table"} {n}\tpage {p}' for k, n, p in floats]
print('\n'.join(out))
if a.out:
    open(a.out, 'w').write('\n'.join(out) + '\n')
