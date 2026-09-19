r"""Flatten the IEEE manuscript into a single pandoc-friendly .tex for DOCX conversion.

Inlines \input{} files (pandoc does not follow them), unwraps \resizebox around tabulars
(pandoc cannot parse it), and replaces IEEEtran-only commands with plain equivalents.
The scientific content and every generated number are untouched.
"""
import pathlib, re
P=pathlib.Path(__file__).resolve().parent
src=(P/'main.tex').read_text()
# journal class + the scope table live here too


AUTHOR=('\\author{Abhinav Kotnala\\\\\n'
        'Department of Computer Science and Engineering\\\\\n'
        'Graphic Era University, Dehradun, India\\\\\n'
        'Email: abhinavkotnala.cse@geu.ac.in}\n')

# 0. expand the generated macros textually. pandoc does not expand user macros inside
#    math mode and drops them silently, which removed every R^2 value from the abstract.
macros={}
mt=(P/'macros.tex').read_text()
for m in re.finditer(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*$', mt, flags=re.M):
    macros[m.group(1)]=m.group(2)
def expand(text):
    for k in sorted(macros,key=len,reverse=True):
        text=re.sub(r'\\'+k+r'(?![A-Za-z])', macros[k].replace('\\','\\\\'), text)
    return text
src=expand(src)
src=src.replace(r'\input{macros}','')

# 1. inline \input{...}
def inline(m):
    f=P/(m.group(1)+('' if m.group(1).endswith('.tex') else '.tex'))
    return f.read_text() if f.exists() else ''
src=re.sub(r'\\input\{([^}]+)\}', inline, src)

# 2. unwrap \resizebox{...}{...}{% <tabular> }  -> <tabular>
def unwrap(text):
    out=[]; i=0
    while True:
        j=text.find('\\resizebox',i)
        if j<0: out.append(text[i:]); break
        out.append(text[i:j])
        k=text.find('{%',j)
        if k<0: out.append(text[j:]); break
        depth=1; p=k+2
        while p<len(text) and depth>0:
            if text[p]=='{': depth+=1
            elif text[p]=='}': depth-=1
            p+=1
        out.append(text[k+2:p-1])
        i=p
    return ''.join(out)
src=unwrap(src)

# 3. IEEEtran-only markup -> plain LaTeX pandoc understands
src=src.replace(r'\documentclass[journal]{IEEEtran}',r'\documentclass[11pt]{article}')
src=src.replace(r'\usepackage{cite,amsmath,amssymb,graphicx,booktabs,url,xcolor,balance}',r'\usepackage{cite,amsmath,amssymb,graphicx,booktabs,url,xcolor}')
src=src.replace(r'\balance','')
src=src.replace(r'\IEEEPARstart{T}{he}','The')
src=src.replace(r'\newcommand{\NI}{\textcolor{red}{\textbf{[NOT IMPLEMENTED]}}}','\\newcommand{\\NI}{\\textbf{[NOT IMPLEMENTED]}}')
src=src.replace(r'\IEEEoverridecommandlockouts','')
# Replace the whole \author{...} block with a flat one-line author, so brace counting
# cannot go wrong (the nested IEEEauthorblock braces are what unbalanced it before).
src=re.sub(r'\\author\{.*?\}\}\s*\n', lambda m: AUTHOR, src, flags=re.S)
src=src.replace(r'\begin{IEEEkeywords}', r'\noindent\textbf{Index Terms---}')
src=src.replace(r'\end{IEEEkeywords}','')
src=src.replace(r'\bibliographystyle{IEEEtran}','')
src=src.replace(r'\bibliography{refs}','')
src=re.sub(r'\\usepackage\[hidelinks\]\{hyperref\}',r'\\usepackage{hyperref}',src)
# NOTE: do not blanket-strip '{%' -- unwrap() already removed the resizebox braces,
# and stripping more unbalances the groups (observed: stray \end{document} error).

# 4. append the bibliography as a plain section from the .bbl (already formatted by BibTeX)
bbl=P/'main.bbl'
if bbl.exists():
    items=re.findall(r'\\bibitem\{[^}]*\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})',
                     bbl.read_text(),flags=re.S)
    refs=['\\section*{References}','\\begin{enumerate}']
    for it in items:
        c=re.sub(r'\\newblock',' ',it)
        c=re.sub(r'\\BIBentry\w*','',c)
        c=re.sub(r'\s+',' ',c).strip().rstrip('.')
        refs.append('\\item '+c+'.')
    refs.append('\\end{enumerate}')
    src=src.replace(r'\end{document}', '\n'.join(refs)+'\n\\end{document}')
# numeric \cite -> [n] matching the bbl order
keys=re.findall(r'\\bibitem\{([^}]*)\}', bbl.read_text()) if bbl.exists() else []
order={k:i+1 for i,k in enumerate(keys)}
def cite(m):
    ks=[k.strip() for k in m.group(1).split(',')]
    return '['+', '.join(str(order.get(k,'?')) for k in ks)+']'
src=re.sub(r'\\cite\{([^}]*)\}', cite, src)

# 5. Inline math -> Unicode text.
#    pandoc emits OMML, which Word renders but LibreOffice/Google Docs often do not
#    (verified: the R^2 values were invisible in the LibreOffice preview). Display
#    equations stay as real math; only short inline expressions are flattened.
import re as _re
SUB=[(r'\mathbb{R}_+^K','\u211d\u208a\u1d37'),(r'\mathrm{SNR}_{\mathrm{ref}}','SNR_ref'),
     (r'\mathrm{SNR}','SNR'),(r'P_{\mathrm{static}}','P_static'),(r'\mathrm{ms}','ms'),
     (r'\sum_k','\u03a3\u2096'),(r'\hat{\eta}','\u03b7\u0302'),(r'\hat{\lambda}','\u03bb\u0302'),
     (r'\lambda_k','\u03bb\u2096'),(r'\alpha','\u03b1'),(r'\beta','\u03b2'),
     (r'\le','\u2264'),(r'\ge','\u2265'),(r'\pm','\u00b1'),(r'\times','\u00d7'),
     (r'\in','\u2208'),(r'\dots','\u2026'),(r'\,',' '),
     ('R^2','R\u00b2'),('b_k','b\u2096'),('d_k','d\u2096'),('l_k','l\u2096'),
     ('s_k','s\u2096'),('e_k','e\u2096'),('r_k','r\u2096'),('w_1','w\u2081'),
     ('w_6','w\u2086'),('N_0','N\u2080'),('-','\u2212')]
def _flatten(m):
    s=m.group(1)
    for a,b in SUB: s=s.replace(a,b)
    s=_re.sub(r'\\[a-zA-Z]+','',s)          # drop any leftover control words
    return s.replace('{','').replace('}','').strip()
# Display equations are flattened too: pandoc emits OMML, which Word renders but
# LibreOffice/Google Docs leave BLANK (verified in the preview). A visible plain-text
# equation beats an invisible typeset one for a .docx deliverable.
EXTRA=[(r"\log_2","log\u2082"),(r"\min","min"),(r"\mathrm{clip}","clip"),
       (r"\frac{d_k - r_k}{d_k}","(d\u2096\u2212r\u2096)/d\u2096"),
       (r"\tfrac{\sum_k r_k}{\sum_k d_k}","(\u03a3\u2096r\u2096)/(\u03a3\u2096d\u2096)"),
       (r"\frac{\sum_k r_k}{\sum_k d_k}","(\u03a3\u2096r\u2096)/(\u03a3\u2096d\u2096)"),
       (r"^{\mathrm{dB}}"," (dB)"),(r"\textstyle",""),(r"\nonumber",""),
       (r"\\"," ;  "),("&",""),(r"\left",""),(r"\right","")]
def _frac(s):
    """Generic \frac{A}{B} -> (A)/(B). Without this the denominator silently merged
    into the numerator and equation (1) lost its division entirely."""
    out=s
    for _ in range(6):
        m2=_re.search(r"\\[dt]?frac\{", out)
        if not m2: break
        i=m2.end()-1; d=0; j=i
        while j<len(out):
            if out[j]=="{": d+=1
            elif out[j]=="}":
                d-=1
                if d==0: break
            j+=1
        num=out[i+1:j]
        k=j+1
        if k<len(out) and out[k]=="{":
            d=0; l=k
            while l<len(out):
                if out[l]=="{": d+=1
                elif out[l]=="}":
                    d-=1
                    if d==0: break
                l+=1
            den=out[k+1:l]
            out=out[:m2.start()]+"("+num+")/("+den+")"+out[l+1:]
        else: break
    return out

SUBDIGIT=str.maketrans("0123456789","\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")
def _cleanup(s):
    """Generic tidy-up so no fragile per-symbol rule is required:
    X_<digits> -> Unicode subscript, X_k -> X\u2096, and stray backslashes removed."""
    s=_re.sub(r"([A-Za-z\u03b1-\u03c9])_\{?(\d+)\}?",
              lambda m: m.group(1)+m.group(2).translate(SUBDIGIT), s)
    s=_re.sub(r"([A-Za-z\u03b1-\u03c9])_\{?k\}?", lambda m: m.group(1)+"\u2096", s)
    s=s.replace("\\","")
    s=_re.sub(r"\s+"," ",s).strip().strip(";").strip()
    s=_re.sub(r",\s*;", ";", s)
    s=_re.sub(r"\s*;\s*", ";   ", s)
    return s.rstrip(",")

def _flatten_display(m):
    s=_frac(m.group(0))
    s=_re.sub(r"\\begin\{(align|equation)\}","",s)
    s=_re.sub(r"\\end\{(align|equation)\}","",s)
    for a,b in EXTRA: s=s.replace(a,b.encode().decode("unicode_escape") if "\\u" in b else b)
    for a,b in SUB: s=s.replace(a,b)
    s=_re.sub(r"\\[a-zA-Z]+","",s)
    s=s.replace("{","").replace("}","")
    s=_cleanup(s)
    return "\n\n\\begin{center}\n"+s+"\n\\end{center}\n\n"
src=_re.sub(r"\\begin\{(align|equation)\}.*?\\end\{\1\}", _flatten_display, src, flags=_re.S)
src=_re.sub(r"\$([^$]{1,80})\$", _flatten, src)

(P/'docx_src.tex').write_text(src)
print('wrote docx_src.tex')
print('  remaining \\input:',src.count('\\input{'),'| resizebox:',src.count('\\resizebox'),
      '| IEEEauthor:',src.count('IEEEauthorblock'),'| unresolved cites:',src.count('[?]'))
