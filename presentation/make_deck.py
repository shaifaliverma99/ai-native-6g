"""M.Tech viva deck. Palette, motif and numbers match report/ and paper/, so the whole
deliverable set reads as one identity. Every figure comes from results/*.csv.
Built with python-pptx (node is unavailable in this environment, so pptxgenjs is out).
"""
import pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
from pptx import Presentation
from pptx.util import Inches as I, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

INK=C(0x12,0x16,0x1C); PAPER=C(0xFF,0xFF,0xFF); TEAL=C(0x0F,0x7B,0x6C)
TEAL_LT=C(0xE4,0xF1,0xEE); AMBER=C(0xB4,0x69,0x0E); AMBER_LT=C(0xFB,0xF0,0xE0)
CRIT=C(0xA3,0x2E,0x26); CRIT_LT=C(0xF9,0xE8,0xE6); SLATE=C(0x58,0x62,0x70)
HAIR=C(0xDF,0xE3,0xE0); ONDARK=C(0xE8,0xED,0xEA)
H='Cambria'; B='Calibri'; M='Courier New'

prs=Presentation(); prs.slide_width=I(13.333); prs.slide_height=I(7.5)
BLANK=prs.slide_layouts[6]

def slide(dark=False):
    s=prs.slides.add_slide(BLANK)
    bg=s.background.fill; bg.solid(); bg.fore_color.rgb=INK if dark else PAPER
    return s

def text(s,t,x,y,w,h,size=14,bold=False,color=INK,font=B,align=PP_ALIGN.LEFT,
         space_after=0,line=None,italic=False):
    tb=s.shapes.add_textbox(I(x),I(y),I(w),I(h)); tf=tb.text_frame
    tf.word_wrap=True; tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
    for i,para in enumerate(str(t).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align
        if space_after: p.space_after=Pt(space_after)
        if line: p.line_spacing=line
        r=p.add_run(); r.text=para
        r.font.size=Pt(size); r.font.bold=bold; r.font.italic=italic
        r.font.color.rgb=color; r.font.name=font
    return tb

def bullets(s,items,x,y,w,h,size=13,color=INK,gap=7):
    tb=s.shapes.add_textbox(I(x),I(y),I(w),I(h)); tf=tb.text_frame; tf.word_wrap=True
    tf.margin_left=0; tf.margin_right=0; tf.margin_top=0
    for i,it in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.space_after=Pt(gap); p.line_spacing=1.18
        r=p.add_run(); r.text='•   '+it
        r.font.size=Pt(size); r.font.color.rgb=color; r.font.name=B
    return tb

def card(s,x,y,w,h,fill=PAPER,edge=HAIR):
    sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,I(x),I(y),I(w),I(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=fill
    sh.line.color.rgb=edge; sh.line.width=Pt(0.75)
    sh.shadow.inherit=False
    if sh.has_text_frame: sh.text_frame.text=''
    return sh

def dot(s,x,y,d,fill,label=None):
    sh=s.shapes.add_shape(MSO_SHAPE.OVAL,I(x),I(y),I(d),I(d))
    sh.fill.solid(); sh.fill.fore_color.rgb=fill; sh.line.fill.background(); sh.shadow.inherit=False
    if label:
        tf=sh.text_frame; tf.text=label; tf.vertical_anchor=MSO_ANCHOR.MIDDLE
        p=tf.paragraphs[0]; p.alignment=PP_ALIGN.CENTER
        p.runs[0].font.size=Pt(14); p.runs[0].font.bold=True
        p.runs[0].font.color.rgb=PAPER; p.runs[0].font.name=B
    return sh

def hline(s,x,y,w,color=TEAL,width=1.75,dash=False):
    ln=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,I(x),I(y),I(w),Pt(width))
    ln.fill.solid(); ln.fill.fore_color.rgb=color; ln.line.fill.background(); ln.shadow.inherit=False
    return ln

def title(s,t,sub=None):
    text(s,t,0.6,0.40,12.1,0.75,34,True,INK,H)
    if sub: text(s,sub,0.6,1.20,12.1,0.40,13.5,False,SLATE)

def style_chart(ch,colors,legend=False,dl_pos=None,dl_size=10):
    ch.has_title=False
    ch.has_legend=legend
    if legend:
        ch.legend.position=XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout=False
        ch.legend.font.size=Pt(11); ch.legend.font.name=B; ch.legend.font.color.rgb=INK
    for i,ser in enumerate(ch.plots[0].series):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb=colors[i%len(colors)]
        ser.format.line.fill.background()
    pl=ch.plots[0]; pl.gap_width=55
    pl.has_data_labels=dl_pos is not None
    if dl_pos is not None:
        dl=pl.data_labels; dl.font.size=Pt(dl_size); dl.font.name=M; dl.font.color.rgb=INK
        dl.number_format='0.000'; dl.number_format_is_linked=False
        try: dl.position=dl_pos
        except Exception: pass
    for ax in (ch.category_axis, ch.value_axis):
        ax.tick_labels.font.size=Pt(10); ax.tick_labels.font.name=B
        ax.tick_labels.font.color.rgb=SLATE
        ax.format.line.color.rgb=HAIR
    ch.category_axis.has_major_gridlines=False
    ch.value_axis.has_major_gridlines=True
    ch.value_axis.major_gridlines.format.line.color.rgb=HAIR
    ch.value_axis.major_gridlines.format.line.width=Pt(0.75)

def notes(s,t): s.notes_slide.notes_text_frame.text=t

# ---------------------------------------------------------------- 1 title
s=slide(True)
text(s,'FINAL VIVA · M.TECH CSE',0.8,1.45,11.7,0.3,12,True,TEAL,M)
text(s,'Artificial Intelligence-Native 6G Networks',0.8,1.90,11.7,1.0,38,True,PAPER,H)
text(s,'Intelligent Resource Management, Network Orchestration,\nand an oracle-bounded answer to when learning actually helps',
     0.8,3.00,11.0,0.9,17,False,ONDARK,B,line=1.35)
hline(s,0.8,4.22,3.2)
text(s,'Abhinav Kotnala',0.8,4.45,6,0.32,15,True,PAPER)
text(s,'Department of Computer Science and Engineering\nGraphic Era University, Dehradun',
     0.8,4.80,6,0.7,12,False,SLATE,B,line=1.25)
for i,(v,l) in enumerate([('15,760','trace records'),('124','tests passing'),('0.81%','gap to optimal')]):
    text(s,v,8.30,4.30+i*0.62,1.9,0.40,20,True,TEAL,M,PP_ALIGN.RIGHT)
    text(s,l,10.35,4.38+i*0.62,2.4,0.32,11,False,ONDARK)
notes(s,'Ten minutes. The headline: we measured what was achievable before claiming an improvement.')

# ---------------------------------------------------------------- 2 problem
s=slide(); title(s,'The problem','One cell, finite capacity, three slices whose targets conflict')
for i,(nm,kind,tgt,col) in enumerate([('eMBB','high rate','50 ms · 80% of demand',TEAL),
                                      ('URLLC','low latency','10 ms · 95% of demand',AMBER),
                                      ('mMTC','delay tolerant','200 ms · 50% of demand',SLATE)]):
    y=2.00+i*1.22; card(s,0.6,y,7.4,1.02)
    dot(s,0.88,y+0.27,0.48,col)
    text(s,nm,1.52,y+0.14,2.2,0.36,17,True,INK,H)
    text(s,kind,1.52,y+0.54,2.6,0.30,12,False,SLATE)
    text(s,tgt,4.20,y+0.34,3.5,0.36,13,False,col,M,PP_ALIGN.RIGHT)
card(s,8.4,2.00,4.3,3.46,TEAL_LT,TEAL_LT)
text(s,'Slices are derived, not assumed',8.72,2.22,3.7,0.7,16,True,TEAL,H,line=1.2)
text(s,'The dataset ships 11 integer application types with no published legend. Each slice is '
       'assigned from that type’s own measured demand and latency statistics.',
     8.72,3.00,3.7,1.5,13,False,INK,B,line=1.3)
text(s,'Zenodo 10.5281/zenodo.21625252',8.72,4.90,3.7,0.3,10,False,SLATE,M)
notes(s,'Conflicting targets are what make this scheduling rather than a formula.')

# ---------------------------------------------------------------- 3 the question
s=slide(True)
text(s,'Surveys report DRL gains of',1.0,1.65,11,0.5,20,False,ONDARK)
text(s,'10–40%',1.0,2.10,11,1.45,80,True,TEAL,H)
text(s,'over traditional baselines.',1.0,3.60,11,0.5,20,False,ONDARK)
text(s,'A figure like that informs only if the baseline is strong.\n'
       'Without knowing what was achievable, an improvement over a weak scheduler\n'
       'cannot be distinguished from intelligence.',
     1.0,4.55,11,1.4,19,False,PAPER,B,line=1.45)
notes(s,'The gap this project addresses. Source: Hurtado Sanchez et al., Sensors 2022.')

# ---------------------------------------------------------------- 4 system flow
s=slide(); title(s,'What the system does','Real trace in, measured metrics out, feedback closes the loop')
for i,(lbl,edge,fill) in enumerate([('Zenodo\n5G trace',TEAL,PAPER),('Slot state\nK users',INK,PAPER),
                                    ('AI controller\nheuristic · DQN · PPO',TEAL,TEAL_LT),
                                    ('Allocation\nΣbₖ ≤ C',TEAL,PAPER),
                                    ('Network model\nrate · latency · power',SLATE,PAPER)]):
    x=0.6+i*2.46
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,I(x),I(2.30),I(2.15),I(1.15))
    sh.fill.solid(); sh.fill.fore_color.rgb=fill; sh.line.color.rgb=edge; sh.line.width=Pt(1.25)
    sh.shadow.inherit=False
    tf=sh.text_frame; tf.word_wrap=True; tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    tf.text=''
    for j,ln in enumerate(lbl.split('\n')):
        p=tf.paragraphs[0] if j==0 else tf.add_paragraph()
        p.alignment=PP_ALIGN.CENTER
        r=p.add_run(); r.text=ln; r.font.size=Pt(12); r.font.bold=True
        r.font.color.rgb=INK; r.font.name=B
    if i<4: hline(s,x+2.16,2.87,0.29,SLATE,1.25)
hline(s,1.65,3.98,9.6,AMBER,1.25)
text(s,'feedback: utilisation · fairness · unmet demand',3.55,4.05,5.9,0.3,11,True,AMBER,B,PP_ALIGN.CENTER)
card(s,2.6,4.70,8.1,1.05,TEAL_LT,TEAL)
text(s,'PER-STEP ORACLE BOUND — the contribution',2.85,4.86,7.6,0.32,14,True,TEAL,H)
text(s,'exhaustive over the 112 discrete actions · best-found over ℝ₊ᴷ  ⇒  achievability gap',
     2.85,5.22,7.6,0.32,12,False,INK)
notes(s,'Orange loop: the controller sees its own effect next epoch. Teal box: what is new here.')

# ---------------------------------------------------------------- 5 real vs modelled
s=slide(); title(s,'What is measured, what is modelled','Stated up front, because it bounds every claim that follows')
card(s,0.6,2.0,5.9,3.55)
text(s,'MEASURED',0.92,2.22,5.2,0.3,12,True,TEAL,M)
bullets(s,['Per-user demand, latency, signal strength',
           '11 application types → 3 slice classes',
           '15,760 records, one day, 5 s granularity'],0.92,2.68,5.25,1.5,13.5)
text(s,'Host CPU, RAM and GPU telemetry is real too — but it measures the machine, not the network.',
     0.92,4.55,5.25,0.8,12,False,SLATE,B,italic=True,line=1.25)
card(s,6.8,2.0,5.9,3.55,AMBER_LT,AMBER_LT)
text(s,'MODELLED IN THIS WORK',7.12,2.22,5.2,0.3,12,True,AMBER,M)
bullets(s,['Cell capacity C and overbooking limit',
           'SNR → spectral-efficiency mapping',
           'Latency inflation and linear power model',
           'Per-slice SLA targets'],7.12,2.68,5.25,1.9,13.5)
text(s,'NOT MODELLED, so never reported as a number: packet loss, CPU/memory allocation, '
       'edge–cloud tiers, VNF placement, routing.',7.12,4.62,5.25,0.9,12,True,CRIT,B,line=1.25)
notes(s,'If asked about packet loss: not modelled, and the dashboard says UNAVAILABLE rather than inventing it.')

# ---------------------------------------------------------------- 6 headline
s=slide(); title(s,'A simple heuristic is already near-optimal',
                 'Composite reward, mean over five evaluation seeds, 112-action space')
cd=CategoryChartData()
cd.categories=['Random','Round-robin','DemandProp','PPO','DQN','DemandProp\n+MaxC/I','DemandProp\n+SmallFirst']
cd.add_series('Reward',(0.3307,0.4695,0.5805,0.5546,0.6135,0.6270,0.6296))
gf=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,I(0.6),I(1.85),I(8.3),I(4.15),cd)
style_chart(gf.chart,[TEAL],legend=False,dl_pos=XL_LABEL_POSITION.OUTSIDE_END)
gf.chart.value_axis.maximum_scale=0.72; gf.chart.value_axis.minimum_scale=0.0
hline(s,9.15,2.32,3.55,TEAL,1.5)
text(s,'PER-STEP ORACLE   0.6347',9.15,2.02,3.55,0.28,10,True,TEAL,M)
card(s,9.15,2.60,3.55,1.55,TEAL_LT,TEAL_LT)
text(s,'0.81%',9.38,2.74,3.15,0.62,32,True,TEAL,M)
text(s,'gap from the best deployable heuristic to the bound',9.38,3.38,3.15,0.65,12,False,INK,B,line=1.25)
card(s,9.15,4.35,3.55,1.65,CRIT_LT,CRIT_LT)
text(s,'DQN and PPO fall below it',9.38,4.50,3.15,0.35,14,True,CRIT,H)
text(s,'DQN  0.6135 ±0.0101\nPPO  0.5546 ±0.0127\nthree training seeds each',
     9.38,4.90,3.15,0.95,12,False,INK,M,line=1.3)
notes(s,'Read the teal dashed line first — that is the ceiling. The best heuristic nearly touches it.')

# ---------------------------------------------------------------- 7 the illusion
s=slide(); title(s,'Two true statements about the same DQN','Only one of them is visible without a bound')
card(s,0.6,2.05,5.9,3.35,TEAL_LT,TEAL_LT)
text(s,'Compared to round-robin',0.92,2.28,5.2,0.35,15,True,TEAL,H)
text(s,'+31%',0.92,2.75,5.2,1.15,60,True,TEAL,H)
text(s,'0.4695 → 0.6135. Publishable, and consistent with the 10–40% reported in the literature.',
     0.92,4.05,5.2,1.0,14,False,INK,B,line=1.3)
card(s,6.8,2.05,5.9,3.35,CRIT_LT,CRIT_LT)
text(s,'Compared to a good heuristic',7.12,2.28,5.2,0.35,15,True,CRIT,H)
text(s,'−2.6%',7.12,2.75,5.2,1.15,60,True,CRIT,H)
text(s,'0.6296 → 0.6135. The learner does not reach a rule that takes four lines to write.',
     7.12,4.05,5.2,1.0,14,False,INK,B,line=1.3)
text(s,'The difference is entirely in the reference point.',0.6,5.70,12.1,0.45,19,True,INK,H,PP_ALIGN.CENTER)
notes(s,'This slide is the argument of the whole thesis. Pause here.')

# ---------------------------------------------------------------- 8 action space
s=slide(); title(s,'Is 112 actions simply too coarse?',
                 'We removed the restriction entirely and allocated per user in ℝ₊ᴷ')
for i,(v,cap,col) in enumerate([('+0.312%','unrestricted optimum over the 112-action\noracle, on 960 identical slots',TEAL),
                                ('1,479,920','objective evaluations of Powell and\nNelder–Mead, 10 starts per slot',INK),
                                ('23 / 120','slots where the search beat the best\ndiscrete action — by 0.166% on average',AMBER)]):
    x=0.6+i*4.07; card(s,x,2.05,3.85,2.30)
    text(s,v,x+0.25,2.27,3.35,0.72,29,True,col,M)
    text(s,cap,x+0.25,3.05,3.35,1.1,12.5,False,INK,B,line=1.3)
card(s,0.6,4.65,12.1,1.55,CRIT_LT,CRIT_LT)
text(s,'0.166% is an order of magnitude below the 2.6% the learned policies trail by.',
     0.92,4.85,11.4,0.4,18,True,CRIT,H)
text(s,'Granularity does not explain the result. The objective is throughput-dominated and its SLA term rewards serving a '
       'user fully, so the optimum sits on corner-type allocations — exactly what the four scheduling disciplines generate.',
     0.92,5.32,11.4,0.75,13,False,INK,B,line=1.3)
notes(s,'Expect this objection from the panel. The answer is measured, not argued.')

# ---------------------------------------------------------------- 9 forecasting
s=slide(); title(s,'The evaluation protocol was broken','Same model, same hyperparameters — only the split changed')
cd=CategoryChartData()
cd.categories=['Chronological\nval','Chronological\ntest','Blocked\nval','Blocked\ntest']
cd.add_series('Transformer',(-0.245,-1.376,0.953,0.938))
cd.add_series('Persistence',(0.369,0.994,0.908,0.879))
gf=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,I(0.6),I(1.95),I(7.9),I(3.95),cd)
style_chart(gf.chart,[TEAL,AMBER],legend=True,dl_pos=XL_LABEL_POSITION.OUTSIDE_END)
gf.chart.value_axis.minimum_scale=-1.7; gf.chart.value_axis.maximum_scale=1.3
card(s,8.75,2.10,3.95,1.85,CRIT_LT,CRIT_LT)
text(s,'Negative R² on both splits',8.98,2.30,3.5,0.35,15,True,CRIT,H)
text(s,'Under the inherited chronological split the Transformer lost to copying the previous value.',
     8.98,2.74,3.5,1.05,12.5,False,INK,B,line=1.3)
card(s,8.75,4.15,3.95,1.80,TEAL_LT,TEAL_LT)
text(s,'Rotating blocked split',8.98,4.35,3.5,0.35,15,True,TEAL,H)
text(s,'R² +0.953 / +0.938, beating persistence by ~22% MAE. The measurement was the defect, not the model.',
     8.98,4.78,3.5,1.05,12.5,False,INK,B,line=1.3)
notes(s,'Cause: one day of blocky regimes, so validation target variance was 0.12x training.')

# ---------------------------------------------------------------- 10 where learning pays
s=slide(); title(s,'Where learning still has something to win','The achievability gap widens with offered load')
cd=CategoryChartData()
cd.categories=['0.5×','1.0×','1.5×','2.0×','3.0×']
cd.add_series('Gap to continuous bound (%)',(0.014,0.169,2.081,1.127,1.703))
cd.add_series('Headroom hidden by discretisation (%)',(0.0,0.107,1.121,0.757,0.584))
gf=s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS,I(0.6),I(1.95),I(7.9),I(3.95),cd)
ch=gf.chart; ch.has_title=False; ch.has_legend=True
ch.legend.position=XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout=False
ch.legend.font.size=Pt(11); ch.legend.font.name=B; ch.legend.font.color.rgb=INK
for i,ser in enumerate(ch.plots[0].series):
    ser.format.line.color.rgb=[AMBER,TEAL][i]; ser.format.line.width=Pt(2.5)
    ser.smooth=False
for ax in (ch.category_axis,ch.value_axis):
    ax.tick_labels.font.size=Pt(10); ax.tick_labels.font.name=B; ax.tick_labels.font.color.rgb=SLATE
    ax.format.line.color.rgb=HAIR
ch.category_axis.has_major_gridlines=False
ch.value_axis.has_major_gridlines=True
ch.value_axis.major_gridlines.format.line.color.rgb=HAIR
ch.value_axis.major_gridlines.format.line.width=Pt(0.75)
card(s,8.75,2.10,3.95,3.80,TEAL_LT,TEAL_LT)
text(s,'The next experiment',8.98,2.30,3.5,0.35,15,True,TEAL,H)
text(s,'Per-slot gain correlates with offered load at r = 0.54. Under congestion more of the '
       'allocation becomes interior, and the extra freedom starts to pay.',8.98,2.76,3.5,1.5,12.5,False,INK,B,line=1.3)
text(s,'Train a controller in the overloaded regime specifically — that is where a learner is '
       'justified, and it is the single most promising direction.',8.98,4.25,3.5,1.5,12.5,False,INK,B,line=1.3)
notes(s,'This turns a negative result into a concrete, bounded next step.')


# ---------------------------------------------------------------- 11a scope audit
s=slide(); title(s,'Scope: implemented, proxy, absent',
                 'Stated before any result, so no claim rests on a component that is not there')
rows=[('Resource allocation · slicing · DRL','IMPLEMENTED',TEAL),
      ('Transformer demand prediction','IMPLEMENTED',TEAL),
      ('Closed-loop orchestration · energy objective','IMPLEMENTED',TEAL),
      ('Achievability (oracle) bounds','IMPLEMENTED',TEAL),
      ('Digital twin · RIS · ISAC · semantic · federated','PROXY ONLY',AMBER),
      ('GNN · LLM / foundation models · multi-agent RL','NOT IMPLEMENTED',CRIT),
      ('Edge/cloud tiers · VNF placement · routing','NOT IMPLEMENTED',CRIT),
      ('Quantum · satellite\u2013terrestrial','NOT IMPLEMENTED',CRIT)]
for i,(nm,st_,col) in enumerate(rows):
    y=1.95+i*0.60; card(s,0.6,y,12.1,0.52)
    text(s,nm,0.92,y+0.13,8.3,0.32,12.5,False,INK,B)
    text(s,st_,9.4,y+0.13,3.0,0.32,11,True,col,M,PP_ALIGN.RIGHT)
card(s,0.6,6.78,12.1,0.0,PAPER,PAPER)
text(s,'Components marked PROXY ONLY are labelled abstractions and support no number in the paper.',
     0.6,6.72,12.1,0.35,12.5,True,SLATE,B,PP_ALIGN.CENTER)
notes(s,'If the panel asks why the topic list is broader than the work: this slide is the answer, '
        'and it is in the paper as Table I on page 2.')

# ---------------------------------------------------------------- 11 negative results
s=slide(); title(s,'Three results that did not go my way','Reported as measured, because a bound cuts both ways')
for i,(hd,dt,col) in enumerate([('Deep RL does not beat the heuristic','DQN 0.6135 · PPO 0.5546  vs  heuristic 0.6296',CRIT),
                                ('My reward redesign made it worse','original reward 0.6200  vs  my multi-objective 0.6135',AMBER),
                                ('The B200 GPU is no faster','training 28.5 s vs 28.3 s on CPU · inference 0.074 vs 0.031 ms',AMBER)]):
    y=2.05+i*1.26; card(s,0.6,y,12.1,1.08)
    dot(s,0.88,y+0.29,0.50,col,str(i+1))
    text(s,hd,1.56,y+0.16,6.4,0.38,16,True,INK,H)
    text(s,dt,1.56,y+0.58,10.8,0.34,12.5,False,SLATE,M)
text(s,'A project that only reports what worked has not been evaluated — it has been advertised.',
     0.6,5.95,12.1,0.45,17,True,INK,H,PP_ALIGN.CENTER)
notes(s,'Say this line. It separates an engineering report from a marketing deck.')

# ---------------------------------------------------------------- 12 defects
s=slide(); title(s,'Engineering: 24 defects found and fixed',
                 'Each with a regression test whose docstring records the original wrong behaviour')
card(s,0.6,2.02,6.0,3.45)
text(s,'11 inherited',0.92,2.24,5.3,0.42,22,True,CRIT,H)
bullets(s,['Invalid forecasting split — R² negative on both splits',
           'No capacity constraint — the problem was trivial',
           'Degenerate MDP — all 28 actions gave identical reward',
           'DQN trained on a 100-row prefix of 15,760',
           'Orchestrator degraded service while printing SUCCESS'],0.92,2.82,5.35,2.4,12.5)
card(s,7.0,2.02,5.7,3.45)
text(s,'13 of my own',7.32,2.24,5.0,0.42,22,True,AMBER,H)
bullets(s,['Three measurement bugs that each flattered a learner',
           'A Streamlit naming collision — 15 blank pages',
           'Unbounded recursion: report runs tests runs report',
           'Three DOCX conversion bugs that deleted content silently'],7.32,2.82,5.05,2.4,12.5)
card(s,0.6,5.62,12.1,1.20,AMBER_LT,AMBER_LT)
text(s,'108 tests passed while a shipped script was completely broken — because nothing executed it.',
     0.92,5.80,11.4,0.35,15,True,AMBER,H)
text(s,'The suite now runs every entry point, from a foreign working directory. Adding that test is what exposed the recursion.',
     0.92,6.22,11.4,0.35,12.5,False,INK)
notes(s,'Being candid about my own 13 shows the verification actually bites.')


# ---------------------------------------------------------------- 12a literature
s=slide(); title(s,'Positioning against the literature',
                 'No ranking: their results come from other traces and are not commensurable with ours')
hdr=['Work','Year','Focus','Achievability bound?']
rows=[['Saad et al., IEEE Network','2020','6G vision and open problems','n/a (position paper)'],
      ['Hurtado S. et al., Sensors','2022','DRL for slicing (survey)','not in surveyed work'],
      ['Eisen & Ribeiro, IEEE TSP','2020','GNN resource allocation','no'],
      ['Shen et al., IEEE TWC','2023','GNN for wireless (theory)','no'],
      ['Brik et al., IEEE COMST','2024','XAI for 6G O-RAN','no'],
      ['Henderson et al., AAAI','2018','Deep-RL evaluation rigour','variance, not achievability'],
      ['This work','2026','Oracle-bounded slice scheduling','yes, per decision epoch']]
colx=[0.75,5.45,6.55,9.90]; colw=[4.6,1.0,3.3,2.7]
for j,h in enumerate(hdr):
    text(s,h,colx[j],2.00,colw[j],0.3,11,True,SLATE,M)
hline(s,0.6,2.36,12.1,HAIR,1.0)
for i,r in enumerate(rows):
    y=2.48+i*0.53; last=(i==len(rows)-1)
    if last: card(s,0.6,y-0.09,12.1,0.54,TEAL_LT,TEAL_LT)
    for j,v in enumerate(r):
        text(s,v,colx[j],y,colw[j],0.34,11.5,last,TEAL if last else INK,B)
text(s,'The operative column is the last one. Supplying that bound \u2014 not a new learner \u2014 is the contribution.',
     0.6,6.45,12.1,0.4,14,True,INK,H,PP_ALIGN.CENTER)
notes(s,'Do not claim superiority over these papers. The point is the missing column.')

# ---------------------------------------------------------------- 13 contribution & limits
s=slide(); title(s,'Contribution and limits','What this work claims, and what it explicitly does not')
card(s,0.6,1.98,5.9,4.05,TEAL_LT,TEAL_LT)
text(s,'Contribution',0.92,2.18,5.2,0.42,20,True,TEAL,H)
bullets(s,['An oracle-bounded evaluation protocol for slice scheduling',
           'Exhaustive bound for the discrete space; exact throughput and best-found composite bounds for ℝ₊ᴷ',
           'A corrected forecasting protocol for single-day, regime-heavy traces',
           'A contended formulation separating measured data from modelling assumptions'],
        0.92,2.76,5.25,3.1,13,INK,9)
card(s,6.8,1.98,5.9,4.05)
text(s,'Limits',7.12,2.18,5.2,0.42,20,True,CRIT,H)
bullets(s,['One day, one cell, 15,760 records — cross-regime generalisation untested',
           'Autocorrelation 0.89 at lag 120, so the forecast result is nowcasting',
           'No packet queueing, mobility, coding or interference',
           'The continuous bound is a search result, so the headroom is a lower estimate',
           'The negative DRL result is a property of this trace, not a general claim'],
        7.12,2.76,5.25,3.1,13,INK,9)
notes(s,'Stating limits before the panel finds them is the point of this slide.')

# ---------------------------------------------------------------- 14 delivered
s=slide(True)
text(s,'Delivered',0.8,0.75,11.7,0.7,34,True,PAPER,H)
for i,(hd,dt) in enumerate([('Two IEEE papers','6-page conference + 8-page journal scope, 16 sections'),
                            ('15-page live dashboard','wired to the real simulator, not mocked'),
                            ('124 automated tests','pyflakes clean, every entry point executed'),
                            ('23 result CSVs','+ 79-row experiment registry with provenance'),
                            ('11 figures, 6 diagrams','all regenerated from the result files'),
                            ('9-page project report','status, defects, results, limits'),
                            ('Research proposal','8-page Phase-II proposal, Word and PDF')]):
    x=0.8+(i%2)*6.1; y=1.72+(i//2)*1.02
    dot(s,x,y+0.09,0.34,TEAL)
    text(s,hd,x+0.55,y,5.3,0.35,15,True,PAPER)
    text(s,dt,x+0.55,y+0.37,5.3,0.32,12,False,SLATE)
hline(s,0.8,5.50,11.7,TEAL,1.5)
text(s,'Quantify what is achievable before claiming an improvement.',0.8,5.75,11.7,0.5,22,True,TEAL,H)
text(s,'An achievability bound costs one exhaustive sweep per slot — the cheapest honesty available to this literature.',
     0.8,6.30,11.7,0.62,13.5,False,ONDARK,B,line=1.25)
notes(s,'Close on the bound. Offer the live dashboard for questions.')

out=ROOT/'presentation'/'AI_Native_6G_viva.pptx'
prs.save(out)
print('deck written:',out,'|',len(prs.slides.__iter__.__self__._sldIdLst),'slides')
