#!/usr/bin/env python3
"""Build index.html, the interactive web version of ../paper/main.tex.

The text is taken verbatim from the LaTeX source; math is rendered with KaTeX
at build time, and the figures are replaced by interactive versions with the
same captions (drawn by app.js, with the mathematics in torus.js and hyper.js).
Figures without an interactive version are shown as pictures, converted from
the PDFs in ../paper/figures with pdftoppm. Run `npm install` once in this
folder, then `python3 build.py`.
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, '..', 'paper')
SRC = os.path.join(PAPER, 'main.tex')

THM_ENVS = {
    'theorem': 'Theorem', 'proposition': 'Proposition', 'lemma': 'Lemma',
    'corollary': 'Corollary', 'definition': 'Definition', 'example': 'Example',
    'remark': 'Remark',
}
PLAIN = {'theorem', 'proposition', 'lemma', 'corollary'}  # italic statements, as in amsart


def die(msg):
    sys.exit('build.py: ' + msg)


def brace(s, i):
    """s[i] == '{'; return the index of the matching '}'."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == '\\':
            continue
        if c == '{' and (j == 0 or s[j - 1] != '\\'):
            depth += 1
        elif c == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return j
    die('unbalanced braces near: ' + s[i:i + 60])


def arg(s, i):
    """Skip spaces from i, read {...}; return (content, index after it)."""
    while i < len(s) and s[i] in ' \t\n':
        i += 1
    if i >= len(s) or s[i] != '{':
        die('expected { near: ' + s[i:i + 60])
    j = brace(s, i)
    return s[i + 1:j], j + 1


def optarg(s, i):
    """Read an optional [...] (brace-aware); return (content or None, index)."""
    k = i
    while k < len(s) and s[k] in ' \t':
        k += 1
    if k < len(s) and s[k] == '[':
        depth = 0
        for j in range(k, len(s)):
            if s[j] == '{':
                depth += 1
            elif s[j] == '}':
                depth -= 1
            elif s[j] == ']' and depth == 0:
                return s[k + 1:j], j + 1
    return None, i


def sub_cmd(s, name, fn):
    """Replace every \\name{arg} by fn(arg)."""
    out, i, pat = [], 0, '\\' + name + '{'
    while True:
        k = s.find(pat, i)
        if k < 0:
            out.append(s[i:])
            return ''.join(out)
        out.append(s[i:k])
        a, j = arg(s, k + len(pat) - 1)
        out.append(fn(a))
        i = j


def lid(label):
    return label.replace(':', '-')


# ---------------------------------------------------------------- source
def expand(path):
    """The source with comments removed and every \\input{file} expanded."""
    t = re.sub(r'(?<!\\)%.*', '', open(path, encoding='utf-8').read())
    return re.sub(r'\\input\{([^}]*)\}',
                  lambda m: expand(os.path.join(PAPER, m.group(1) + ('' if m.group(1).endswith('.tex') else '.tex'))), t)


tex = expand(SRC)
pre, rest = tex.split('\\begin{document}', 1)
body = rest.split('\\end{document}', 1)[0]
# layout commands of the printed version
body = re.sub(r'\\(?:begin|end)\{samepage\}|\\(?:smallskip|medskip|bigskip|par|noindent|FloatBarrier)(?![A-Za-z])', '', body)

macros = {}
for m in re.finditer(r'\\(?:re)?newcommand\{(\\\w+)\}(?:\[\d\])?\{(.*)\}\s*$', pre, re.M):
    macros[m.group(1)] = m.group(2)
for m in re.finditer(r'\\DeclareMathOperator\{(\\\w+)\}\{(\w+)\}', pre):
    macros[m.group(1)] = '\\operatorname{%s}' % m.group(2)

m = re.search(r'\\title(?:\[[^\]]*\])?\{', pre)
title_tex, _ = arg(pre, m.end() - 1)
title_tex = title_tex.replace('\\\\', ' ')
authors = []
for m in re.finditer(r'\\author\{([^}]*)\}\s*\\address\{([^}]*)\}\s*\\email\{([^}]*)\}', pre):
    authors.append(m.groups())

body = body.replace('\\maketitle', '')


def drop_pdfstring(s):
    """\\texorpdfstring{A}{B} -> A."""
    out, i, pat = [], 0, '\\texorpdfstring{'
    while True:
        k = s.find(pat, i)
        if k < 0:
            out.append(s[i:])
            return ''.join(out)
        a, j = arg(s, k + len(pat) - 1)
        _, j = arg(s, j)
        out.append(s[i:k] + a)
        i = j


body = drop_pdfstring(body)
title_tex = drop_pdfstring(title_tex)

# ---------------------------------------------------------------- figures
figures = []  # (label, caption tex)


def take_figures(s):
    out, i = [], 0
    while True:
        k = s.find('\\begin{figure}', i)
        if k < 0:
            out.append(s[i:])
            return ''.join(out)
        e = s.index('\\end{figure}', k)
        chunk = s[k:e]
        cap, _ = arg(chunk, chunk.index('\\caption') + len('\\caption'))
        label = re.search(r'\\label\{([^}]*)\}', chunk).group(1)
        figures.append((label, cap))
        out.append(s[i:k] + '\n\n\x00FIG%d\x00\n\n' % (len(figures) - 1))
        i = e + len('\\end{figure}')


body = take_figures(body)

# ---------------------------------------------------------------- math
labels = {}   # label -> (number text, kind)
maths = []    # (tex, display)
eqno = 0


def add_math(t, display):
    maths.append((t, display))
    return len(maths) - 1


def math_repl(m):
    global eqno
    if m.group(1) is not None:          # equation environment
        t = m.group(1)
        lab = re.search(r'\\label\{([^}]*)\}', t)
        t = re.sub(r'\\label\{[^}]*\}', '', t)
        tag = re.search(r'\\tag\{(.*?)\}', t)
        if tag:
            num = '\u22c6' if 'star' in tag.group(1) else tag.group(1)
        else:
            eqno += 1
            num = str(eqno)
            t = t + '\\tag{%d}' % eqno
        i = add_math(t.strip(), True)
        if lab:
            labels[lab.group(1)] = (num, 'eq')
            return '\x02%d:%s\x02' % (i, lab.group(1))
        return '\x02%d:\x02' % i
    if m.group(2) is not None:
        i = add_math('\\begin{align*}' + m.group(2) + '\\end{align*}', True)
        return '\x02%d:\x02' % i
    if m.group(3) is not None:
        i = add_math(m.group(3).strip(), True)
        return '\x02%d:\x02' % i
    return '\x01%d\x01' % add_math(m.group(4), False)


MATH_RE = re.compile(r'\\begin\{equation\}(.*?)\\end\{equation\}'
                     r'|\\begin\{align\*\}(.*?)\\end\{align\*\}'
                     r'|\\\[(.*?)\\\]'
                     r'|\$(.+?)\$', re.S)
body = MATH_RE.sub(math_repl, body)
figures = [(lab, MATH_RE.sub(math_repl, cap)) for lab, cap in figures]
title_tex = MATH_RE.sub(math_repl, title_tex)

# ---------------------------------------------------------------- numbering pass
cites = {k: n + 1 for n, k in enumerate(re.findall(r'\\bibitem\{([^}]*)\}', body))}
toc = []        # (level, id, number, title tex)
statements = []  # (id, heading text tex)
sec = sub = thm = letter = 0
last = None
TOK = re.compile(r'\\section\{|\\subsection(\*?)\{|\\begin\{(%s)\}|\\label\{([^}]*)\}' % '|'.join(THM_ENVS))
for m in TOK.finditer(body):
    if m.group(0) == '\\section{':
        sec += 1; sub = 0; thm = 0
        last = (str(sec), 'sec')
    elif m.group(0).startswith('\\subsection'):
        if m.group(1):
            last = None
        else:
            sub += 1
            last = ('%d.%d' % (sec, sub), 'sec')
    elif m.group(2) == 'theorem':      # Theorem A, B, ... as in the paper
        letter += 1
        last = (chr(64 + letter), 'thm')
    elif m.group(2):
        thm += 1
        last = ('%d.%d' % (sec, thm), 'thm')
    elif m.group(3):
        if last is None:
            die('label without a numbered item: ' + m.group(3))
        labels[m.group(3)] = last
        last = None
for n, (lab, _) in enumerate(figures):
    labels[lab] = (str(n + 1), 'fig')

# ---------------------------------------------------------------- inline text
LINKS = [True]


def ref_html(key, paren=False):
    if key not in labels:
        die('undefined reference ' + key)
    num, kind = labels[key]
    text = html.escape(num)
    if LINKS[0]:
        a = '<a class="ref" href="#%s" data-t="%s">%s</a>' % (lid(key), lid(key), text)
    else:
        a = '<span class="ref">%s</span>' % text
    return '(' + a + ')' if paren else a


ACCENTS = {"'": '\u0301', '`': '\u0300', '"': '\u0308', '^': '\u0302'}


def accents(s):
    """Text accents such as \\'e and \\"a, as single characters."""
    return re.sub(r"""\\(['`"^])\{?([A-Za-z])\}?""",
                  lambda m: unicodedata.normalize('NFC', m.group(2) + ACCENTS[m.group(1)]), s)


def inline(s):
    s = html.escape(accents(s), quote=False)
    s = s.replace('``', '\u201c').replace("''", '\u201d')
    s = s.replace('---', '\u2014').replace('--', '\u2013')
    s = s.replace('~', '\u00a0').replace('\\,', '\u2009')
    s = sub_cmd(s, 'emph', lambda a: '<em>' + a + '</em>')
    s = sub_cmd(s, 'textup', lambda a: a)
    s = sub_cmd(s, 'textbf', lambda a: '<strong>' + a + '</strong>')
    s = sub_cmd(s, 'eqref', lambda a: ref_html(a, True))
    s = sub_cmd(s, 'ref', ref_html)

    def cite(m):
        opt, keys = m.group(1), m.group(2).split(',')
        parts = ', '.join('<a class="cite" href="#bib-%s">%d</a>' % (k.strip(), cites[k.strip()]) for k in keys)
        return '[' + parts + (', ' + opt if opt else '') + ']'
    s = re.sub(r'\\cite(?:\[([^\]]*)\])?\{([^}]*)\}', cite, s)
    s = re.sub(r'\\label\{[^}]*\}', '', s)
    if '\\' in s.replace('\\\\', ''):
        bad = re.findall(r'\\[A-Za-z]+', s)
        if bad:
            die('unconverted commands %s in: %s' % (bad, s[:120]))
    return s.strip()


# ---------------------------------------------------------------- defined terms
# Mentions of a defined term link to its definition and preview it (PREVIEWS).  A definition is a
# definition environment, a fact (J1)-(C3), or a source paragraph, recognized by a phrase in it.
TERM_PARAS = {
    'term-connection': r'A \emph{connection}',
    'term-anti': r'this current is \emph{anti-invariant}',
}
TERMS = [  # (pattern, target, only after the definition, preview)
    (r'carr(?:y|ies|ying)\s+the\s+winding', 'term-connection', False, 'carries'),
    (r'connections?(?!\s+for\s+\$)', 'term-connection', True, 'connection'),
    (r'anti-invariant', 'term-anti', True, 'anti'),
]
TERM_RE = re.compile('|'.join(r'(?P<t%d>\b(?:%s))' % (i, t[0]) for i, t in enumerate(TERMS))
                     + r'|\((?P<fact>[JLC]\d)\)')
SYMBOLS = [  # the same for symbols inside formulas
    (re.compile(r'\\cC(?![A-Za-z])'), 'term-connection', 'connection'),
    (re.compile(r'(?<![A-Za-z\\])T_u(?![A-Za-z])'), 'term-connection', 'Tu'),
]


# What the preview of each term shows: its definition, reworded to stand on its own.
PREVIEWS = {
    'connection': r'A \emph{connection} $\cC$ for $u$ consists of $m$ oriented Lipschitz paths from $N_{\sigma(i)}$ to '
                  r'$P_i$ for a permutation $\sigma$, together with finitely many oriented closed Lipschitz curves. '
                  r'$L(\cC)$ is its total length.',
    'carries': r'A connection $\cC$ \emph{carries the winding} of $u$, written $\cC\sim u$, if '
               r'\[\int_{\cC}\omega=T_u(\omega)=\frac1{2\pi}\int_Mj(u)\wedge\omega\] for every smooth closed $1$-form $\omega$.',
    'Tu': r'The current of $u$ is $T_u(\omega)=\frac1{2\pi}\int_Mj(u)\wedge\omega$ on smooth $1$-forms.',
    'anti': r'A current $T$ on the orientation cover is \emph{anti-invariant} if $\tau_\#T=-T$.',
}


def preview_html(t):
    t = re.sub(r'\\(?:label|tag)\{[^}]*\}', '', t)  # numbered displays lose their numbers here
    t = t.replace(r'\begin{equation}', r'\[').replace(r'\end{equation}', r'\]')
    t = re.sub(r',\s*\\\]$', r'.\\]', t)
    out = []
    for p in re.split('(\x02\\d+:\x02)', MATH_RE.sub(math_repl, t)):
        if p.startswith('\x02'):
            out.append('<div class="eq">\x03%s\x03</div>' % p.strip('\x02:'))
        elif p.strip():
            out.append('<p>%s</p>' % inline(p))
    return ''.join(out)


homes = []         # the definitions being typeset; they do not link to themselves
defined = set()    # the definitions reached so far
mentions = []      # (target, text), for the summary


def link_symbols(i):
    t, display = maths[i]
    for pat, target, key in SYMBOLS:
        if target not in homes:
            def link(m):
                mentions.append((target, m.group(0)))
                return r'\href{#%s/%s}{%s}' % (target, key, m.group(0))
            t = pat.sub(link, t)
    maths[i] = (t, display)


def rich(s):
    """inline(s), with the defined terms and symbols linked."""
    for i in re.findall('\x01(\\d+)\x01', s):
        link_symbols(int(i))

    def link(m):
        if m.group('fact'):
            target, text, cls, pre = 'fact-' + m.group('fact'), m.group('fact'), 'ref', ''
        else:
            _, target, after, key = TERMS[int(m.lastgroup[1:])]
            text, cls, pre = m.group(0), 'ref term', ' data-p="pre-%s"' % key
            if after and target not in defined:
                return m.group(0)
        if target in homes:
            return m.group(0)
        mentions.append((target, text))
        a = '<a class="%s" href="#%s" data-t="%s"%s>%s</a>' % (cls, target, target, pre, text)
        return '(' + a + ')' if m.group('fact') else a
    parts = re.split(r'(<a .*?</a>|<[^>]+>)', inline(s))
    return ''.join(p if p.startswith('<') else TERM_RE.sub(link, p) for p in parts)


# ---------------------------------------------------------------- blocks
ENV_RE = re.compile(r'\\begin\{(\w+\*?)\}')
after_proof = {}  # theorem label -> extra html placed after its proof
state = {'sec': 0, 'thm_label': None}


def find_end(s, env, start):
    """Index of the \\end{env} matching a \\begin{env} that ended at start."""
    depth, i = 1, start
    b, e = '\\begin{%s}' % env, '\\end{%s}' % env
    while True:
        nb, ne = s.find(b, i), s.find(e, i)
        if ne < 0:
            die('missing ' + e)
        if 0 <= nb < ne:
            depth += 1; i = nb + len(b)
        else:
            depth -= 1
            if depth == 0:
                return ne
            i = ne + len(e)


hcount = [0, 0]


def heading(s):
    m = re.match(r'\s*\\(sub)?section(\*?)\{', s)
    if not m:
        return None, s
    t, j = arg(s, m.end() - 1)
    lab = re.match(r'\s*\\label\{([^}]*)\}', s[j:])
    starred = bool(m.group(2))
    if m.group(1):
        if not starred:
            hcount[1] += 1
    else:
        hcount[0] += 1
        hcount[1] = 0
    num = None if starred else ('%d.%d' % tuple(hcount) if m.group(1) else str(hcount[0]))
    if lab:
        j += lab.end()
        hid = lid(lab.group(1))
        if labels[lab.group(1)][0] != num:
            die('section numbering mismatch at ' + lab.group(1))
    else:
        hid = re.sub(r'[^a-z0-9]+', '-', t.lower()).strip('-')
    level = 3 if m.group(1) else 2
    toc.append((level, hid, num, t))
    numtxt = '<span class="num">%s</span> ' % num if num else ''
    return '<h%d id="%s">%s%s</h%d>' % (level, hid, numtxt, inline(t), level), s[j:]


def para_html(chunk):
    home = next((t for t, phrase in TERM_PARAS.items() if phrase in chunk), None)
    if home is None or home in defined:
        return ''.join(para_parts(chunk))
    defined.add(home)
    homes.append(home)
    out = para_parts(chunk)
    homes.pop()
    if not out[0].startswith('<p>'):
        die('definition does not start with text: ' + home)
    out[0] = '<p class="def" id="%s">' % home + out[0][3:]
    return ''.join(out)


def para_parts(chunk):
    out, cont = [], False
    parts = re.split(r'(\x02\d+:[^\x02]*\x02|\x00FIG\d+\x00)', chunk)
    for p in parts:
        if not p.strip():
            continue
        if p.startswith('\x02'):
            i, lab = p.strip('\x02').split(':', 1)
            ida = ' id="%s"' % lid(lab) if lab else ''
            link_symbols(int(i))
            out.append('<div class="eq"%s>\x03%s\x03</div>' % (ida, i))
            cont = True
        elif p.startswith('\x00FIG'):
            out.append(figure_html(int(p.strip('\x00')[3:])))
            cont = False
        else:
            out.append('<p%s>%s</p>' % (' class="cont"' if cont else '', rich(p)))
            cont = False
    return out


def text_blocks(s):
    out = []
    for chunk in re.split(r'\n\s*\n', s):
        if not chunk.strip():
            continue
        while True:
            h, chunk = heading(chunk)
            if h is None:
                break
            out.append(h)
        if chunk.strip():
            out.append(para_html(chunk))
    return ''.join(out)


def items(s, ordered):
    parts = re.split(r'\\item', s)
    lis, n = [], 0
    for p in parts[1:]:
        lab, j = optarg(p, 0)
        n += 1
        label = inline(lab) if lab is not None else ('(%d)' % n if ordered else '\u2022')
        fact = re.fullmatch(r'\(([JLC]\d)\)', label)
        home = 'fact-' + fact.group(1) if fact else None
        homes.append(home)
        defined.add(home)
        lis.append('<li%s><span class="il">%s</span><div class="ib">%s</div></li>'
                   % (' id="%s"' % home if home else '', label, blocks(p[j:])))
        homes.pop()
    return '<ul class="items">%s</ul>' % ''.join(lis)


def blocks(s):
    out, i = [], 0
    while True:
        m = ENV_RE.search(s, i)
        if not m:
            out.append(text_blocks(s[i:]))
            return ''.join(out)
        out.append(text_blocks(s[i:m.start()]))
        env = m.group(1)
        end = find_end(s, env, m.end())
        inner = s[m.end():end]
        i = end + len('\\end{%s}' % env)
        if env in THM_ENVS:
            opt, j = optarg(inner, 0)
            lab = re.match(r'\s*\\label\{([^}]*)\}', inner[j:])
            if not lab:
                die('theorem environment without label')
            key = lab.group(1)
            inner = inner[j + lab.end():]
            num = labels[key][0]
            head = '%s %s' % (THM_ENVS[env], num)
            statements.append((lid(key), head, opt))
            state['thm_label'] = key
            title = ' <span class="tt">(%s)</span>' % inline(opt) if opt else ''
            cls = 'thm plain' if env in PLAIN else 'thm'
            homes.append(lid(key))
            defined.add(lid(key))
            out.append('<div class="%s %s" id="%s"><div class="th"><span class="tn">%s.</span>%s</div>%s</div>'
                       % (cls, env, lid(key), head, title, blocks(inner)))
            homes.pop()
        elif env == 'proof':
            opt, j = optarg(inner, 0)
            name = inline(opt) if opt else 'Proof'
            of = re.search(r'\\ref\{([^}]*)\}', opt or '')
            out.append('<div class="proof"' + (' id="proof-%s"' % lid(of.group(1)) if of else '') + '><button class="ph" type="button" aria-expanded="true">'
                       '<span class="pn">%s.</span><span class="pt">show proof</span></button>'
                       '<div class="pb">%s<span class="qed" aria-hidden="true">\u220e</span></div></div>'
                       % (name, blocks(inner[j:])))
            extra = after_proof.get(state['thm_label'])
            if extra:
                out.append(extra)
        elif env in ('itemize', 'enumerate'):
            out.append(items(inner, env == 'enumerate'))
        elif env == 'abstract':
            out.append('<div class="abstract"><span class="an">Abstract.</span> %s</div>' % blocks(inner))
        elif env == 'thebibliography':
            entries = re.split(r'\\bibitem\{([^}]*)\}', inner)[1:]
            lis = ''.join('<li id="bib-%s"><span class="bn">[%d]</span><span>%s</span></li>'
                          % (entries[k], cites[entries[k]], inline(entries[k + 1]))
                          for k in range(0, len(entries), 2))
            out.append('<h2 id="references">References</h2><ol class="bib">%s</ol>' % lis)
            toc.append((2, 'references', None, 'References'))
        else:
            die('unknown environment ' + env)


# ---------------------------------------------------------------- figures (interactive)
def tex_inline(t):
    """Run a short LaTeX string (from a figure label) through the same pipeline."""
    t = MATH_RE.sub(math_repl, t)
    t = t.replace('\\\\', '\x04')
    LINKS[0] = False
    try:
        h = inline(t)
    finally:
        LINKS[0] = True
    return h.replace('\x04', '<br>')


def seg(group, items, first=0):
    """A row of toggle buttons; items are (value, html)."""
    return ''.join('<button type="button" class="seg" data-%s="%s" aria-pressed="%s">%s</button>'
                   % (group, v, 'true' if k == first else 'false', h) for k, (v, h) in enumerate(items))


def canvas(cid, label, cls=''):
    return ('<div class="sqfig%s"><canvas id="%s" role="img" aria-label="%s"%s></canvas></div>'
            % (' ' + cls if cls else '', cid, label, ' tabindex="0"' if ('drag' in cls or 'turn' in cls) else ''))


def stepper(name, html_label, value):
    return ('<span class="stp" data-stp="%s"><span>%s</span><button type="button" data-s="-1" aria-label="decrease %s">\u2212</button>'
            '<output>%d</output><button type="button" data-s="1" aria-label="increase %s">+</button></span>'
            % (name, html_label, name, value, name))


PICTURES = os.path.join(HERE, 'figures')


def picture(name, alt):
    """A static figure: ../paper/figures/name.pdf as figures/name.png."""
    png = os.path.join(PICTURES, name + '.png')
    pdf = os.path.join(PAPER, 'figures', name + '.pdf')
    if not os.path.exists(png) or os.path.getmtime(png) < os.path.getmtime(pdf):
        os.makedirs(PICTURES, exist_ok=True)
        if not shutil.which('pdftoppm'):
            die('pdftoppm is needed to convert ' + pdf)
        subprocess.run(['pdftoppm', '-png', '-r', '220', '-singlefile', pdf, png[:-4]], check=True)
    return '<div class="pic"><img src="figures/%s.png" alt="%s" loading="lazy"></div>' % (name, html.escape(alt))


def figure_html(n):
    label, cap = figures[n]
    caption = '<figcaption><span class="fn">Figure %d.</span> %s</figcaption>' % (n + 1, rich(cap))
    if label == 'fig:cut':
        w = ('<div class="ctl" id="cutctl"><span class="ctl-l">Argument</span>%s</div>%s'
             '<p class="readout" id="cutout" aria-live="polite"></p>'
             % (seg('cp', [('0', 'shortest cut'), ('1', 'arc and closed curve'), ('2', 'plus the boundary of a disc')]),
                canvas('cutcv', 'An argument of one map, shaded, with the curve across which it jumps'))
             + '<details class="still"><summary>The printed figure</summary>%s%s</details>'
             % (picture('torus-cuts', 'Two cuts for the same map on the square torus'),
                picture('torus3d', 'The two cuts on a torus in space')))
    elif label == 'fig:dipole':
        w = ('<div class="ctl"><label for="dipeps">ε</label><input type="range" id="dipeps" min="4" max="100" value="42">'
             '<output id="dipepsv" for="dipeps">0.42</output></div>%s<p class="readout" id="dipout" aria-live="polite"></p>'
             % canvas('dipcv', 'The dipole map: arrows inside a thin lens between two vortices', 'wide')
             + '<details class="still"><summary>The printed figure</summary>%s%s</details>'
             % (picture('elementary-dipole', 'The elementary dipole'), picture('thin', 'The dipole as the lens gets thin')))
    elif label == 'fig:matching':
        w = ('<div class="ctl" id="torusctl"><span class="ctl-l">Pairs</span>%s%s%s</div>'
             '<div class="ctl"><span class="ctl-l">Lattice</span>%s</div>'
             '<div class="ctl"><span class="ctl-l">View</span>%s</div>'
             '<div class="ctl"><span class="ctl-l">Background</span>%s</div>%s'
             '<p class="readout" id="torusout" aria-live="polite"></p>'
             % (seg('tp', [('1', '1'), ('2', '2'), ('3', '3')]),
                stepper('D1', '<i>D</i><sub>1</sub>', 1), stepper('D2', '<i>D</i><sub>2</sub>', 0),
                seg('tl', [('sq', 'square'), ('hex', 'hexagonal'), ('skew', 'skew')]),
                seg('tv', [('fd', 'fundamental domain'), ('plane', 'plane'), ('space', 'in space')]),
                seg('tb', [('map', 'the map'), ('phase', 'an argument that jumps across the thick cut')]),
                canvas('toruscv', 'The torus with draggable vortices, a minimizing cut and a minimal connection', 'drag')))
    elif label == 'fig:octagon':
        w = ('<div class="ctl"><span class="ctl-l">View</span>%s</div>'
             '<div class="ctl" id="genusctl"><span class="ctl-l">Class</span>%s</div>%s'
             '<p class="readout" id="genusout" aria-live="polite"></p>'
             % (seg('gv', [('oct', 'octagon'), ('cover', 'universal cover')]),
                ''.join(stepper('H%d' % (d + 1), '<span class="pc%d"><i>h</i><sub>%d</sub></span>' % (d, d + 1), 1 if d == 0 else 0) for d in range(4)),
                canvas('genuscv', 'A regular octagon with paired sides, two draggable vortices and a minimizing cut', 'drag'))
             + '<details class="still"><summary>The printed figure</summary>%s</details>'
             % picture('octagon', 'A vortex pair and one turn across a collar on the octagon'))
    elif label == 'fig:classes':
        w = picture('classes', 'Two maps in the same class on the octagon: a segment with a closed geodesic, and a single longer arc')
    elif label == 'fig:genus2-3d':
        w = ('<div class="ctl" id="g3ctl"><span class="ctl-l">Cut</span>%s</div>%s'
             '<p class="readout" id="g3out" aria-live="polite"></p>'
             % (seg('g3', [('u', 'of <i>u</i>: segment and closed curve'), ('w', 'of <i>w</i>: one arc'), ('both', 'both')]),
                canvas('g3cv', 'A genus-two surface in space with two cut systems of the same class; drag to turn it', 'wide turn'))
             + '<details class="still"><summary>The printed figure</summary>%s</details>'
             % picture('genus2-3d', 'The two cut systems on a genus-two surface in space'))
    elif label == 'fig:klein':
        w = ('<div class="ctl" id="kleinctl"><span class="ctl-l">Map</span>%s</div>%s'
             '<p class="readout" id="kleinout" aria-live="polite"></p>'
             % (seg('kp', [('w', 'the winding <i>v</i><sub>1</sub>'), ('v', 'two vortices of degree two')]),
                canvas('kleincv', 'The Klein bottle on its orientation cover, with a draggable point and its image', 'drag'))
             + canvas('klein3cv', 'The same cuts on a Klein bottle in space; drag to turn it', 'turn') + '<p class="readout" id="klein3out" aria-live="polite"></p>')
    elif label == 'fig:levels':
        w = picture('levels', 'A level set of a map on the sphere')
    elif label == 'fig:gluing':
        w = picture('gluing', 'Gluing dipoles along curves')
    elif label == 'fig:gap':
        w = (picture('gap', 'The thin Klein bottle on its orientation cover')
             + '<div class="ctl" id="gapctl"><span class="ctl-l">In space</span>%s</div>%s'
             '<p class="readout" id="gap3out" aria-live="polite"></p>'
             % (seg('gp', [('a', '(a) the shortest matching'), ('b', '(b) the paired diagonals')]),
                canvas('gap3cv', 'The thin Klein bottle in space with the two cuts; drag to turn it', 'turn')))
    elif label == 'fig:duality':
        w = ('<div class="ctl"><span class="ctl-l">Energy</span>%s</div>'
             '<div class="ctl"><span class="ctl-l">Winding</span>%s%s<span class="ctl-l">View</span>%s</div>%s'
             '<p class="readout" id="calout" aria-live="polite"></p>'
             % (seg('cb', [('S', '<i>Σ</i>(<i>u</i>): harmonic form <i>h</i>'), ('R', '<i>Σ</i>′(<i>u</i>): Lipschitz function <i>f</i>')]),
                stepper('D1', '<i>D</i><sub>1</sub>', 1), stepper('D2', '<i>D</i><sub>2</sub>', 0),
                seg('cv', [('fd', 'the square'), ('space', 'in space')]),
                canvas('calcv', 'The square torus with two draggable vortices, a minimizing cut and the levels of its calibration', 'drag turn')))
    else:
        die('no figure for ' + label)
    return '<figure class="figure" id="%s">%s%s</figure>' % (lid(label), w, caption)


# ---------------------------------------------------------------- assemble
main_html = blocks(body)
title_html = inline(title_tex)
previews = ''.join('<div id="pre-%s">%s</div>' % (k, preview_html(t)) for k, t in PREVIEWS.items())
for target in sorted({t for t, _ in mentions} | set(TERM_PARAS)):
    if 'id="%s"' % target not in main_html:
        die('no definition found for ' + target)

stmts = ''.join('<li><a href="#%s" class="ref" data-t="%s">%s</a>%s</li>'
                % (i, i, h, (' <span class="tt">%s</span>' % inline(o)) if o else '') for i, h, o in statements)
toc_html = ''.join('<li class="l%d"><a href="#%s">%s%s</a></li>'
                   % (lv, i, ('<span class="num">%s</span> ' % n) if n else '', inline(t)) for lv, i, n, t in toc)

proc = subprocess.run(['node', os.path.join(HERE, 'render-math.js'), json.dumps(macros)],
                      input=json.dumps([{'tex': t, 'display': d} for t, d in maths]),
                      capture_output=True, text=True)
if proc.returncode:
    die('KaTeX failed:\n' + proc.stderr)
rendered = [re.sub(r'<a href="#([^"/]+)/(\w+)"', r'<a class="ref sym" tabindex="-1" data-t="\1" data-p="pre-\2" href="#\1"', r)
            for r in json.loads(proc.stdout)]


def put_math(h):
    h = re.sub('\x03(\\d+)\x03', lambda m: rendered[int(m.group(1))], h)
    # a formula and the punctuation after it stay on one line
    return re.sub('\x01(\\d+)\x01([,.;:)]*)', lambda m: ('<span class="nw"><span class="im">%s</span>%s</span>' if m.group(2) else
                  '<span class="im">%s</span>%s') % (rendered[int(m.group(1))], m.group(2)), h)


authors_html = ''.join('<div class="au"><span class="aun">%s</span><span>%s</span><span>%s</span></div>'
                       % tuple(html.escape(x).replace('--', '\u2013') for x in a) for a in authors)

page = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
page = (page.replace('{{TITLE}}', put_math(title_html))
            .replace('{{AUTHORS}}', authors_html)
            .replace('{{TOC}}', put_math(toc_html))
            .replace('{{STATEMENTS}}', put_math(stmts))
            .replace('{{BODY}}', put_math(main_html))
            .replace('{{PREVIEWS}}', put_math(previews)))
for ch in '\x00\x01\x02\x03\x04':
    if ch in page:
        die('placeholder left in output: %r' % ch)
open(os.path.join(HERE, 'index.html'), 'w', encoding='utf-8').write(page)

# KaTeX stylesheet and fonts, served with the page (woff2 only)
kdir = os.path.join(HERE, 'node_modules', 'katex', 'dist')
os.makedirs(os.path.join(HERE, 'katex', 'fonts'), exist_ok=True)
css = open(os.path.join(kdir, 'katex.min.css'), encoding='utf-8').read()
css = re.sub(r'src:url\((fonts/[^)]+\.woff2)\) format\("woff2"\)[^;}]*', r'src:url(\1) format("woff2")', css)
open(os.path.join(HERE, 'katex', 'katex.min.css'), 'w', encoding='utf-8').write(css)
for f in os.listdir(os.path.join(kdir, 'fonts')):
    if f.endswith('.woff2'):
        shutil.copy(os.path.join(kdir, 'fonts', f), os.path.join(HERE, 'katex', 'fonts', f))
print('index.html: %d KB, %d formulas, %d statements, %d figures, %d links to definitions'
      % (len(page) // 1024, len(maths), len(statements), len(figures), len(mentions)))
