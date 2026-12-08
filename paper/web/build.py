#!/usr/bin/env python3
"""Build index.html, the interactive web version of ../main-expository.tex.

The text is taken verbatim from the LaTeX source; math is rendered with KaTeX
at build time, and the figures are replaced by interactive versions with the
same captions (drawn by app.js, with the mathematics in torus.js).  Run `npm install` once in this folder, then
`python3 build.py`.
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'main-expository.tex')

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
tex = open(SRC, encoding='utf-8').read()
pre, rest = tex.split('\\begin{document}', 1)
body = rest.split('\\end{document}', 1)[0]
body = re.sub(r'(?<!\\)%.*', '', body)

macros = {}
for m in re.finditer(r'\\(?:re)?newcommand\{(\\\w+)\}(?:\[\d\])?\{(.*)\}\s*$', pre, re.M):
    macros[m.group(1)] = m.group(2)
for m in re.finditer(r'\\DeclareMathOperator\{(\\\w+)\}\{(\w+)\}', pre):
    macros[m.group(1)] = '\\operatorname{%s}' % m.group(2)

m = re.search(r'\\title(?:\[[^\]]*\])?\{', pre)
title_tex, _ = arg(pre, m.end() - 1)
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
sec = sub = thm = 0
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


def inline(s):
    s = html.escape(s, quote=False)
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
    'term-cut': r'A \emph{cut system} for',
    'term-minconn': r'\emph{minimal connection}',
    'term-jacobian': r'The \emph{distributional Jacobian}',
    'term-bv': r'has \emph{bounded variation} if',
    'term-lifting': r'A \emph{lifting} of',
    'term-boundary': r'The \emph{boundary} of a current',
    'term-mass': r'The \emph{mass} of a',
    'term-integral': r'is \emph{integer rectifiable} if',
    'term-Tu': 'is a flow along the level lines',
    'term-displacement': r'The \emph{displacement} of a',
    'term-cover': r'be the \emph{orientation cover}',
    'term-anti': r'is \emph{anti-invariant} if',
}
TERMS = [  # (pattern, target, only after the definition, preview)
    (r'vortex\s+measure', 'def-vortex', False, 'vortexmeasure'),
    (r'cut\s+systems?', 'term-cut', False, 'cutsys'),
    (r'carr(?:y|ies)\s+(?:the|its)\s+winding', 'term-cut', False, 'carries'),
    (r'minimal\s+connections?', 'term-minconn', False, 'minconn'),
    (r'(?:distributional\s+)?Jacobians?', 'term-jacobian', True, 'jacobian'),
    (r'jump\s+sets?', 'term-bv', True, 'jumpset'),
    (r'liftings?', 'term-lifting', True, 'lifting'),
    (r'cut\s+currents?', 'lem-lifting-current', False, 'cutcurrent'),
    (r'admissible\s+cuts?', 'def-admissible', False, 'admissible'),
    (r'integral\s+(?:currents?|cycles?)', 'term-integral', True, 'integral'),
    (r'cycles?\b', 'term-boundary', True, 'cycle'),
    (r'mass(?!es)\b', 'term-mass', True, 'mass'),
    (r'displacements?', 'term-displacement', True, 'displacement'),
    (r'orientation\s+cover', 'term-cover', False, 'cover'),
    (r'anti-invariant', 'term-anti', True, 'anti'),
]
TERM_RE = re.compile('|'.join(r'(?P<t%d>\b(?:%s))' % (i, t[0]) for i, t in enumerate(TERMS))
                     + r'|\((?P<fact>[JLC]\d)\)')
SYMBOLS = [  # the same for symbols inside formulas
    (re.compile(r'\\Aclass(?![A-Za-z_])'), 'def-admissible', 'admissible'),
    (re.compile(r'\\Lift(?![A-Za-z])'), 'term-lifting', 'lifting'),
    (re.compile(r'\\Ic(?![A-Za-z])(?:_1)?'), 'term-integral', 'integral'),
    (re.compile(r'\\Zforms(?![A-Za-z])'), 'term-integral', 'zforms'),
    (re.compile(r'\\Mass(?![A-Za-z])'), 'term-mass', 'mass'),
    (re.compile(r'(?<![A-Za-z\\])B_u(?![A-Za-z])'), 'def-vortex', 'vortexmeasure'),
    (re.compile(r'(?<![A-Za-z\\])T_u(?![A-Za-z])'), 'term-Tu', 'Tu'),
    (re.compile(r'\\cC(?![A-Za-z])'), 'term-cut', 'cutsys'),
]


# What the preview of each term shows: its definition, reworded to stand on its own.
PREVIEWS = {
    'vortexmeasure': r'A point $a$ where $u$ has degree $d_a\ne0$ on small positive circles is a \emph{vortex}. '
                     r'The \emph{vortex measure} is \[B_u=\sum_{a\in A}d_a\delta_a=\sum_{i=1}^m(\delta_{P_i}-\delta_{N_i}),\] '
                     r'with the positive vortices $P_i$ and the negative ones $N_i$ repeated according to $|d_a|$.',
    'cutsys': r'A \emph{cut system} for $u$ is a finite family $\cC$ of oriented curves: $m$ arcs, each from a negative '
              r'vortex $N_{\sigma(i)}$ to a positive vortex $P_i$, and finitely many closed curves.',
    'carries': r'A cut system $\cC$ \emph{carries the winding} of $u$ if \[\int_{\cC}\omega=\frac1{2\pi}\int_Mj(u)\wedge\omega\] '
               r'for every smooth closed $1$-form $\omega$ on $M$.',
    'minconn': r'A \emph{minimal connection} matches the positive and the negative vortices in the cheapest way; its length is '
               r'\[\min_\sigma\sum_{i=1}^m\dist_g(N_{\sigma(i)},P_i).\]',
    'jacobian': r'The \emph{distributional Jacobian} of $u$ is $Ju=\frac12\rd j(u)$, that is, '
                r'$\langle Ju,f\rangle=\frac12\int_Mj(u)\wedge\rd f$. If $u$ has finitely many singular points, $Ju=\pi B_u$.',
    'jumpset': r'The \emph{jump set} $J_\phi$ of a function of bounded variation is where it has two one-sided limits '
               r'$\phi^-<\phi^+$; it is a countable union of pieces of curves.',
    'lifting': r'A \emph{lifting} of $u$ is a function $\phi\in\BV(M;\R)$ with $e^{\ri\phi}=u$ almost everywhere: a phase '
               r'that may jump. $\Lift(u)$ is the set of liftings.',
    'cutcurrent': r'The \emph{cut current} of a lifting $\phi$ is $T_\phi=T_u+\partial\bbr{\phi/(2\pi)}$: the jump set of '
                  r'$\phi$, oriented with the larger value of $\phi$ on its left, with multiplicity $(\phi^+-\phi^-)/(2\pi)$.',
    'admissible': r'The \emph{admissible cuts} of $u$ are the integral currents $T$ with $\partial T=B_u$ and '
                  r'$T(\omega)=T_u(\omega)$ for every smooth closed $1$-form $\omega$. They form the class $\Aclass(u)$.',
    'integral': r'An \emph{integral} $1$-current is a countable sum of oriented curves with integer multiplicities and finite '
                r'total length, whose boundary is a finite sum of point masses with integer coefficients. '
                r'$\Ic_1(M)$ is the set of them, and $\Zforms(M)$ the space of smooth closed $1$-forms.',
    'zforms': r'$\Zforms(M)$ is the space of smooth closed $1$-forms on $M$.',
    'cycle': r'The boundary of a current is $\partial T(\omega)=T(\rd\omega)$. A \emph{cycle} is a current with $\partial T=0$.',
    'mass': r'The \emph{mass} of a $1$-current is $\Mass(T)=\sup\{T(\omega):|\omega|_g\le1\}$. For a curve without '
            r'overlaps it is the length.',
    'displacement': r'The \emph{displacement} of a $1$-current $T$ on $\T^2$ is $(T(\rd x),T(\rd y))$. For a curve it is the '
                    r'difference between the endpoints of a lift to the plane.',
    'cover': r'The \emph{orientation cover} $\varpi:\widetilde M\to M$ of a nonorientable surface is an oriented surface with '
             r'an isometric involution $\tau$ that reverses the orientation and has no fixed points, such that $M=\widetilde M/\tau$.',
    'anti': r'A current $T$ on the orientation cover is \emph{anti-invariant} if $\tau_\#T=-T$, where '
            r'$\tau_\#T(\omega)=T(\tau^*\omega)$.',
    'Tu': r'The current of $u$ is $T_u(\omega)=\frac1{2\pi}\int_Mj(u)\wedge\omega$. Its boundary is $B_u$, and it flows '
          r'along the level lines of the phase.',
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


ROAD_NODES = [
    ('L32', 1, 1, 'lem:lifting-current', r'Lemma~\ref{lem:lifting-current}\\ phases are cuts\\ (uses (L2), (C1))'),
    ('L41', 2, 1, 'lem:classes', r'Lemma~\ref{lem:classes}\\ smooth maps realize\\ every winding'),
    ('L61', 3, 1, 'lem:flux', r'Lemma~\ref{lem:flux}\\ flux: $b=s+2\pi K$\\ (uses (J1))'),
    ('T33', 1, 2, 'thm:currents', r'Theorem~\ref{thm:currents}\\ $\Sigma=2\pi\min_{\mathcal A(u)}\mathbf M$\\ (uses (L1))'),
    ('P42', 2, 2, 'prop:relaxed', r"Proposition~\ref{prop:relaxed}\\ $\Sigma'$ is a matching\\ (uses (C2))"),
    ('P51', 1, 3, 'prop:curves', r'Proposition~\ref{prop:curves}\\ minimizers are\\ systems of geodesics'),
    ('T12', 2, 3, 'thm:main', r'Theorem~\ref{thm:main}\\ the surface formulas'),
    ('T62', 3, 3, 'thm:torus', r'Theorem~\ref{thm:torus}\\ the flat torus'),
    ('T71', 1, 4, 'thm:nonorientable', r'Theorem~\ref{thm:nonorientable}\\ nonorientable surfaces\\ (with Lemma~\ref{lem:realization})'),
    ('P82', 2, 4, 'prop:general', r'Proposition~\ref{prop:general}\\ infinitely many vortices'),
    ('P66', 3, 4, 'prop:cover', r'Proposition~\ref{prop:cover}\\ other surfaces:\\ the universal cover'),
]
ROAD_EDGES = [
    ('L32', 'T33', 's', 'n'), ('T33', 'P42', 'e', 'w'), ('L41', 'P42', 's', 'n'), ('T33', 'P51', 's', 'n'),
    ('P51', 'T12', 'e', 'w'), ('P42', 'T12', 's', 'n'), ('T12', 'T62', 'e', 'w'), ('L61', 'T62', 's', 'n'),
    ('L32', 'T71', 'w', 'w', 'loop'), ('P42', 'T71', 'sw', 'ne'), ('T12', 'P82', 's', 'n'), ('T12', 'P66', 'se', 'nw'),
]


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


def figure_html(n):
    label, cap = figures[n]
    caption = '<figcaption><span class="fn">Figure %d.</span> %s</figcaption>' % (n + 1, rich(cap))
    if label == 'fig:field':
        w = ('<div class="ctl" id="fieldctl"><span class="ctl-l">Map</span>%s'
             '<label class="chk"><input type="checkbox" id="fieldcut" checked> shortest cut</label></div>'
             '<div class="ctl"><span class="ctl-l">View</span>%s</div>%s'
             '<p class="readout" id="fieldout" aria-live="polite"></p>'
             % (seg('fp', [('0', '<i>e</i><sup><i>ix</i></sup>'), ('1', '<i>e</i><sup><i>i</i>(<i>x</i>+2<i>y</i>)</sup>'),
                           ('2', 'a pair of vortices'), ('3', 'the pair times <i>e</i><sup><i>ix</i></sup>')]),
                seg('fv', [('flat', 'the square'), ('space', 'in space')]),
                canvas('fieldcv', 'A map from the torus to the circle, by colour and arrows, with a shortest cut', 'turn')))
    elif label == 'fig:flow':
        w = ('<div class="ctl" id="flowctl"><span class="ctl-l">Map</span>%s</div>'
             '<div class="ctl"><label class="chk"><input type="checkbox" id="flowcut"> shortest cut</label>'
             '<button type="button" class="seg" id="flowplay" aria-pressed="true">pause</button></div>%s'
             '<p class="readout" id="flowout" aria-live="polite"></p>'
             % (seg('fl', [('0', '<i>e</i><sup><i>ix</i></sup>'), ('1', 'a pair'), ('2', 'the pair times <i>e</i><sup><i>ix</i></sup>'),
                           ('3', 'two pairs'), ('4', 'a collar map <i>v<sub>c</sub></i>')]),
                canvas('flowcv', 'The current of a map on the torus, drawn as small moving arrows along the level lines of the phase')))
    elif label == 'fig:roadmap':
        nodes = ''.join('<button type="button" class="node%s" data-n="%s" data-t="%s" style="grid-column:%d;grid-row:%d"><span class="nl">%s</span></button>'
                        % (' main' if k == 'T12' else '', k, lid(t), c, r, tex_inline(lab))
                        for k, c, r, t, lab in ROAD_NODES)
        data = json.dumps([list(e) for e in ROAD_EDGES])
        w = ('<div class="legend"><span class="lg sel">selected</span><span class="lg anc">used in its proof</span>'
             '<span class="lg desc">relies on it</span></div>'
             '<div class="scroll"><div class="graph road" id="road" data-edges=\'%s\'><svg class="edges" aria-hidden="true"></svg>%s</div></div>'
             '<div class="gpanel" id="roadpanel" aria-live="polite"></div>' % (data, nodes))
    elif label == 'fig:cut':
        w = ('<div class="ctl" id="cutctl"><span class="ctl-l">Phase</span>%s</div>%s'
             '<p class="readout" id="cutout" aria-live="polite"></p>'
             % (seg('cp', [('0', 'shortest cut'), ('1', 'arc and closed curve'), ('2', 'plus the boundary of a disc')]),
                canvas('cutcv', 'A phase of one map, shaded, with the curve across which it jumps')))
    elif label == 'fig:dipole':
        w = ('<div class="ctl"><label for="dipeps">\u03b5</label><input type="range" id="dipeps" min="4" max="100" value="42">'
             '<output id="dipepsv" for="dipeps">0.42</output></div>%s<p class="readout" id="dipout" aria-live="polite"></p>'
             % canvas('dipcv', 'The dipole map: arrows inside a thin lens between two vortices', 'wide'))
    elif label == 'fig:torus':
        w = ('<div class="ctl" id="torusctl"><span class="ctl-l">Pairs</span>%s%s%s</div>'
             '<div class="ctl"><span class="ctl-l">Lattice</span>%s</div>'
             '<div class="ctl"><span class="ctl-l">View</span>%s</div>'
             '<div class="ctl"><span class="ctl-l">Background</span>%s</div>%s'
             '<p class="readout" id="torusout" aria-live="polite"></p>'
             % (seg('tp', [('1', '1'), ('2', '2'), ('3', '3')]),
                stepper('D1', '<i>D</i><sub>1</sub>', 1), stepper('D2', '<i>D</i><sub>2</sub>', 0),
                seg('tl', [('sq', 'square'), ('hex', 'hexagonal'), ('skew', 'skew')]),
                seg('tv', [('fd', 'fundamental domain'), ('plane', 'plane'), ('space', 'in space')]),
                seg('tb', [('map', 'the map'), ('phase', 'a phase that jumps across the thick cut')]),
                canvas('toruscv', 'The torus with draggable vortices, a minimizing cut and a minimal connection', 'drag')))
    elif label == 'fig:klein':
        w = ('<div class="ctl" id="kleinctl"><span class="ctl-l">Map</span>%s</div>%s'
             '<p class="readout" id="kleinout" aria-live="polite"></p>'
             % (seg('kp', [('w', 'the winding <i>v</i><sub>1</sub>'), ('v', 'two vortices of degree two')]),
                canvas('kleincv', 'The Klein bottle on its orientation cover, with a draggable point and its image', 'drag')))
    elif label == 'fig:genus2':
        w = ('<div class="ctl"><span class="ctl-l">View</span>%s</div>'
             '<div class="ctl" id="genusctl"><span class="ctl-l">Class</span>%s</div>%s'
             '<p class="readout" id="genusout" aria-live="polite"></p>'
             % (seg('gv', [('oct', 'octagon'), ('cover', 'universal cover')]),
                ''.join(stepper('H%d' % (d + 1), '<span class="pc%d"><i>h</i><sub>%d</sub></span>' % (d, d + 1), 1 if d == 0 else 0) for d in range(4)),
                canvas('genuscv', 'A regular octagon with paired sides, two draggable vortices and a minimizing cut', 'drag')))
    elif label == 'fig:annulus':
        w = ('<div class="ctl"><span class="ctl-l">Domain</span>%s%s</div>'
             '<div class="ctl"><label for="annR"><i>R</i></label><input type="range" id="annR" min="150" max="400" value="250">'
             '<output id="annRv" for="annR">2.50</output><span class="ctl-l">Background</span>%s</div>%s'
             '<p class="readout" id="annout" aria-live="polite"></p>'
             % (seg('av', [('ann', 'annulus'), ('disc', 'disc')]), stepper('d', '<i>d</i>', 1),
                seg('ab', [('map', 'the map'), ('phase', 'a phase')]),
                canvas('annuluscv', 'An annulus or a disc with the map e to the i d theta and a radial cut')))
    else:
        die('no interactive figure for ' + label)
    return '<figure class="figure" id="%s">%s%s</figure>' % (lid(label), w, caption)


after_proof['lem:flux'] = (
    '<aside class="try" id="try-flux" aria-label="Interactive check of the slice degrees">'
    '<div class="ctl"><span class="ctl-l">Try it: move the slices</span>'
    '<span class="sl"><label for="slicey">height <i>y</i></label><input type="range" id="slicey" min="0" max="400" value="130"></span>'
    '<span class="sl"><label for="slicex">abscissa <i>x</i></label><input type="range" id="slicex" min="0" max="400" value="250"></span></div>'
    + canvas('slicecv', 'A map on the torus with one horizontal and one vertical slice')
    + '<p class="readout" id="sliceout" aria-live="polite"></p></aside>')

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
