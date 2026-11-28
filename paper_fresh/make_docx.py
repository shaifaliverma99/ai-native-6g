r"""Flatten main.tex for pandoc and build main.docx.
Expands generated macros, inlines tables, unwraps \resizebox, renders the TikZ flowchart
and PDF figures to PNG (Word cannot embed TikZ/PDF via pandoc)."""
import pathlib, re, subprocess, shutil
P = pathlib.Path(__file__).resolve().parent
D = P/'docx_build'; D.mkdir(exist_ok=True); (D/'figures').mkdir(exist_ok=True)
src = (P/'main.tex').read_text()
macros = {m.group(1): m.group(2) for m in re.finditer(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*$', (P/'macros.tex').read_text(), flags=re.M)}
for k in sorted(macros, key=len, reverse=True):
    src = re.sub(r'\\'+k+r'(?![A-Za-z])', lambda m, v=macros[k]: v, src)
src = src.replace(r'\input{macros}', '')

# --- TikZ diagrams -> PNG (every tikzpicture wrapped in \resizebox)
style = re.search(r'\\tikzset\{.*?\n\}\n', src, flags=re.S).group(0)
pat = re.compile(r'\\resizebox\{[^}]*\}\{!\}\{%\s*(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})\}', re.S)
for n, mt in enumerate(list(pat.finditer(src)), 1):
    (D/f'flow{n}.tex').write_text('\\documentclass[border=4pt]{standalone}\\usepackage{amssymb,tikz}\n\\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,shapes.geometric,calc}\n'
                              + style + '\\begin{document}\n' + mt.group(1) + '\n\\end{document}\n')
    subprocess.run(['pdflatex', '-interaction=nonstopmode', f'flow{n}.tex'], cwd=D, check=True, capture_output=True)
    subprocess.run(['pdftoppm', '-r', '220', '-png', '-singlefile', f'flow{n}.pdf', f'figures/fig_flow{n}'], cwd=D, check=True)
cnt = iter(range(1, 99))
src = pat.sub(lambda mt: '\\includegraphics[width=\\textwidth]{figures/fig_flow%d.png}' % next(cnt), src)

# --- inline tables, unwrap resizebox
src = re.sub(r'\\input\{([^}]+)\}', lambda m: (P/(m.group(1)+'.tex')).read_text(), src)
def unwrap(t):
    while True:
        j = t.find('\\resizebox')
        if j < 0: return t
        a = t.index('{', t.index('}', j) + 1)            # after {\columnwidth}
        a = t.index('{', a) if t[a-1] != '}' else a
        k, depth = a, 0
        while True:
            depth += (t[k] == '{') - (t[k] == '}')
            if depth == 0: break
            k += 1
        t = t[:j] + t[a+1:k] + t[k+1:]
src = unwrap(src)

# --- figures -> png
for f in re.findall(r'figures/(fig_\w+)\.pdf', src):
    subprocess.run(['pdftoppm', '-r', '200', '-png', '-singlefile', str(P/'figures'/(f+'.pdf')), str(D/'figures'/f)], check=True)
src = src.replace('.pdf}', '.png}').replace('.pdf', '.png')

# --- IEEEtran-only commands
src = re.sub(r'\\documentclass\[.*?\]\{IEEEtran\}', r'\\documentclass{article}', src)
src = re.sub(r'\\tikzset\{.*?\n\}\n', '', src, flags=re.S)
src = re.sub(r'\\(usepackage|usetikzlibrary)(\[[^\]]*\])?\{(tikz|arrows[^}]*)\}', '', src)
src = re.sub(r'\\author\{.*?\n\\maketitle', r'\\author{Shaifali Verma (shaifaliverma1052@gmail.com), Prof. (Dr.) Shailendra Narayan Singh (shailendranarayansingh.cse@geu.ac.in), Dr. Deepak Asrani (deepakasrani.cse@geu.ac.in)\\\\Department of Computer Science and Engineering, Graphic Era (Deemed to be) University, Dehradun, India}\n\\maketitle', src, flags=re.S)
src = re.sub(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}', r'\\noindent\\textbf{Keywords:} \1', src, flags=re.S)
src = src.replace('\\balance', '').replace('\\bibliographystyle{IEEEtran}', '\\bibliographystyle{ieeetr}')
src = re.sub(r'\\begin\{figure\*\}\[t\]', r'\\begin{figure}', src); src = src.replace('\\end{figure*}', '\\end{figure}')
src = src.replace('\\begin{abstract}', '\\begin{abstract}')
shutil.copy(P/'refs.bib', D/'refs.bib')
(D/'docx_src.tex').write_text(src)
subprocess.run(['pandoc', 'docx_src.tex', '-o', str(P/'main.docx'), '--from=latex', '--to=docx', '--number-sections',
                '--citeproc', '--bibliography=refs.bib', '--resource-path=.'], cwd=D, check=True)
print('built', P/'main.docx')
