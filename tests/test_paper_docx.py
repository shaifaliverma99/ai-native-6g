"""Tests for the manuscript and its DOCX export.

The DOCX is produced by flattening the IEEE LaTeX source (paper/make_docx_src.py).
Two failure modes found during development are guarded here because both silently
DELETE content rather than erroring:
  * a bare `%` in the flattened .tex is a LaTeX comment and truncates the rest of the
    line (it removed ", which is impossible for a superset");
  * user macros used inside math are dropped by pandoc (it removed every R^2 value).
"""
import pathlib, re, subprocess, shutil
import pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]
P=ROOT/'paper'

def _pandoc():
    return shutil.which('pandoc') is not None

def test_manuscript_sources_exist():
    for f in ['main.tex','refs.bib','make_tables.py','make_docx_src.py','build.sh']:
        assert (P/f).exists(), f

def test_pdf_and_docx_built():
    assert (P/'main.pdf').exists() and (P/'main.pdf').stat().st_size>50_000
    assert (P/'main.docx').exists() and (P/'main.docx').stat().st_size>15_000

def test_flattened_source_has_no_bare_percent():
    """A bare % is a LaTeX comment and silently swallows the rest of the line."""
    f=P/'docx_src.tex'
    if not f.exists(): pytest.skip('run paper/make_docx_src.py')
    bad=[l for l in f.read_text().splitlines()
         if re.search(r'(?<!\\)%', l) and not l.lstrip().startswith('%')]
    assert not bad, f'unescaped % truncates content: {bad[:2]}'

def test_flattened_source_is_fully_resolved():
    f=P/'docx_src.tex'
    if not f.exists(): pytest.skip('run paper/make_docx_src.py')
    t=f.read_text()
    for bad in ['\\input{','\\resizebox','IEEEauthorblock','[?]','textcolor{red}']:
        assert bad not in t, f'{bad} left in the flattened source'
    assert t.count('{')==t.count('}'), 'unbalanced braces'

@pytest.mark.skipif(not _pandoc(),reason='pandoc not installed')
def test_docx_retains_every_headline_number():
    """Macros used inside math were silently dropped by pandoc; this catches a relapse."""
    out=subprocess.run(['pandoc',str(P/'main.docx'),'-t','plain'],
                       capture_output=True,text=True,timeout=300).stdout
    flat=out.replace('\n',' ')
    for n in ['0.6347','0.6296','0.6135','0.5546','0.312','0.166','0.953','0.938',
              '0.245','1.376','0.369','0.994','960','112']:
        assert n in flat, f'{n} missing from the DOCX'
    for phrase in ['which is impossible for a superset','not testbed measurements',
                   'nowcasting','oracle']:
        assert phrase in flat.lower(), f'missing: {phrase}'

@pytest.mark.skipif(not _pandoc(),reason='pandoc not installed')
def test_docx_has_the_tables_and_references():
    out=subprocess.run(['pandoc',str(P/'main.docx'),'-t','plain'],
                       capture_output=True,text=True,timeout=300).stdout
    assert out.lower().count('table')>=6, 'tables missing from the DOCX'
    assert 'References' in out and 'Sensors' in out, 'bibliography missing'

def test_display_equations_are_visible_not_omml():
    """Word renders OMML, LibreOffice and Google Docs often do not, so the three
    display equations are flattened to Unicode text instead."""
    f=P/'docx_src.tex'
    if not f.exists(): pytest.skip('run paper/make_docx_src.py')
    t=f.read_text()
    assert t.count('\\begin{center}')>=3, 'display equations were not flattened'
    assert '\\begin{align}' not in t and '\\begin{equation}' not in t

def test_author_block_is_filled_in():
    t=(P/'main.tex').read_text()
    assert 'Author Name(s)' not in t and '[Author names]' not in t
    assert 'VERIFY BEFORE SUBMISSION' in t, 'the inferred affiliation must stay flagged'

def test_related_work_cites_verified_sources():
    t=(P/'main.tex').read_text()
    for key in ['hurtado2022drl','henderson2018matters','bergmeir2018cv','viswanath2002opportunistic']:
        assert '\\cite{'+key in t or key in t, f'{key} not cited'
    assert '\\section{Related Work}' in t
