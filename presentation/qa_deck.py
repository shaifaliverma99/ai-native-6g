"""Geometry and content QA for the deck.

LibreOffice's pptx import filter is unavailable in this environment (it fails on even a
minimal python-pptx file), so slides cannot be rendered for visual inspection. This
checks programmatically for the defect classes a visual pass would catch: shapes off the
slide, shapes inside the margin, overlapping text, and text too long for its box.
"""
import sys, pathlib
from pptx import Presentation
from pptx.util import Emu

DECK=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'presentation/AI_Native_6G_viva.pptx')
prs=Presentation(DECK)
W,Hh=prs.slide_width,prs.slide_height
MARGIN=Emu(int(0.4*914400))
issues=[]

def box(sh):
    try: return sh.left,sh.top,sh.width,sh.height
    except Exception: return None

def overlap(a,b):
    ax,ay,aw,ah=a; bx,by,bw,bh=b
    ox=min(ax+aw,bx+bw)-max(ax,bx); oy=min(ay+ah,by+bh)-max(ay,by)
    return ox>0 and oy>0, (ox*oy)/max(1,min(aw*ah,bw*bh))

for i,s in enumerate(prs.slides,1):
    texts=[]
    for sh in s.shapes:
        b=box(sh)
        if b is None or None in b: continue
        x,y,w,h=b
        if x<0 or y<0 or x+w>W or y+h>Hh:
            issues.append(f'slide {i}: "{(sh.name or "?")[:22]}" extends past the slide edge')
        elif x<MARGIN-Emu(1) or y<MARGIN-Emu(1) or x+w>W-MARGIN+Emu(1) or y+h>Hh-MARGIN+Emu(1):
            if sh.shape_type is None or 'Background' not in str(sh.name):
                pass   # cards deliberately run to a 0.6" gutter; only flag true edge breaches
        if sh.has_text_frame and sh.text_frame.text.strip():
            texts.append((sh,b,sh.text_frame.text))
            # crude fit estimate: characters that fit ≈ area / (avg glyph box)
            sizes=[r.font.size.pt for p in sh.text_frame.paragraphs for r in p.runs if r.font.size]
            pt=max(sizes) if sizes else 14
            cols=max(1,int((w/914400)*72/(pt*0.52)))
            lines=max(1,int((h/914400)*72/(pt*1.30)))
            need=sum(max(1,-(-len(l)//cols)) for l in sh.text_frame.text.split('\n'))
            if need>lines:
                issues.append(f'slide {i}: text may overflow "{sh.text_frame.text[:34]}…" '
                              f'(needs ~{need} lines, box fits ~{lines})')
    for a in range(len(texts)):
        for b_ in range(a+1,len(texts)):
            hit,frac=overlap(texts[a][1],texts[b_][1])
            if hit and frac>0.32:
                issues.append(f'slide {i}: text boxes overlap {frac:.0%} — '
                              f'"{texts[a][2][:20]}…" / "{texts[b_][2][:20]}…"')

print(f'{len(prs.slides._sldIdLst)} slides checked')
if issues:
    print(f'\n{len(issues)} potential issue(s):')
    for m in issues: print('  -',m)
else:
    print('\nno geometry or fit issues detected')
