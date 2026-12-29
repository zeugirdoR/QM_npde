"""Render a two-page experiment note with ReportLab and Lato."""
import json,sys
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
root=Path(__file__).resolve().parent
d=json.loads((root/'actual/hardware.json').read_text())
m=d['methods']
a,b=m['ibm_coherent'],m['ibm_dephased']
D=d['coherent_minus_other']
for f,r in [('Reg','Regular'),('Bold','Bold'),('Heavy','Heavy')]:
    pdfmetrics.registerFont(TTFont(f,'/usr/share/fonts/truetype/lato/Lato-'+r+'.ttf'))
pdfmetrics.registerFont(TTFont('Code','/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
c=Canvas(sys.argv[1],pagesize=(612,792))
c.setTitle('Seven-qubit Droplet density estimation on IBM Fez')
c.setAuthor('QM_npde experiment record')
navy='#102F44'; ink='#203C4B'; dim='#446070'; teal='#006F67'; blue='#244B96'; gray='#D4E0E5'; mist='#F1F6F7'; ice='#EBF1FC'; mint='#E5F5F0'; white='#FFFFFF'
def text(x,y,s,sz=10,font='Reg',color=ink,right=False):
    c.setFillColor(HexColor(color)); c.setFont(font,sz)
    (c.drawRightString if right else c.drawString)(x,792-y,s)
def rule(y,x1=42,x2=570,color=gray,w=.65):
    c.setLineWidth(w); c.setStrokeColor(HexColor(color));c.line(x1,792-y,x2,792-y)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col)); c.rect(x,792-y-h,w,h,fill=1,stroke=0)
def para(y,s,width=528,x=42,sz=10.7,lead=14.1,font='Reg',col=ink):
    for line in simpleSplit(s,font,sz,width):
        text(x,y,line,sz,font,col); y+=lead
    return y
def header(n,title):
    text(42,36,'QM_npde     /     HARDWARE EXPERIMENT',9,'Heavy',teal)
    text(570,36,'IBM FEZ      /      29 DEC 2026      /      '+str(n)+' OF 2',8.7,'Bold',dim,True)
    rule(46,color=teal,w=1.6)
    text(42,82,title,24.5,'Heavy',navy)
def foot(n):
    rule(753)
    text(42,770,'QM_npde    /    Seven-qubit Droplet pilot',8.7,'Bold',dim)
    text(570,770,'IBM Quantum Open Plan     /     ibm_fez     /     '+str(n),8.7,'Reg',dim,True)
    c.showPage()
def table(y,rows,ends,h=22,hi=None,sz=10.4):
    hi=hi or {}
    for i,row in enumerate(rows):
        bg=navy if i==0 else hi.get(i, (mist if i%2==0 else white))
        box(42,y,528,h,bg)
        for j,s in enumerate(row):
            font='Bold' if i==0 or i in hi else 'Reg'
            col=white if i==0 else (teal if bg==mint else blue if bg==ice else ink)
            x=ends[j]
            text(x,y+h*.67,s,sz if i else 9.1,font,col,j>0)
        y+=h
    rule(y)
    return y
header(1,'Seven-qubit density estimation on IBM Fez')
para(109,'Both circuits completed on the same physical processor. Classical random swaps produced a lower mean Hellinger distance than either hardware circuit and finished about 788 times faster than the coherent job. This pilot found no quantum advantage.',sz=11.6,lead=15.3)
text(42,172,'Accuracy and elapsed time',15,'Heavy',navy)
text(570,172,'Lower values are better in both columns.',9.1,'Reg',dim,True)
rows=[['Estimator','Mean H','Time for 25 fits']]
for key,label in [('ibm_coherent','IBM coherent Droplet'),('ibm_dephased','IBM dephased Droplet'),('sampled_swaps','CPU random swaps, 64 draws'),('exact_dephased','CPU exact dephased means'),('exact_coherent','CPU exact coherent means'),('pilot','CPU validation-selected pilot'),('half_count','CPU half-count histogram'),('empirical','CPU empirical histogram')]:
    r=m[key];s=r['seconds']['total']
    rows.append([label,format(r['mean_H'],'.5f'),f'{s:.3f} s' if s>1 else f'{1000*s:.3f} ms'])
table(185,rows,[51,396,559],22,{1:ice,2:ice,3:mint})
para(402,'We scored 24 independent samples, each with 256 observations in three dimensions. Six samples came from each of four known densities. A 25th archived input had no known population law. It counted toward elapsed time and served as a circuit check only.',sz=10.4,lead=13.7)
text(42,465,'Did coherence reduce the error?',15,'Heavy',navy)
text(42,484,'Difference in mean Hellinger distance, coherent IBM minus the indicated comparator',10.2,'Reg',dim)
xmin,xmax=208,468
def fx(v):return xmin+(v+.005)/.015*(xmax-xmin)
for val in (-.005,0,.005,.010):
    x=fx(val);box(x-.35,499,.7,103,dim if val==0 else gray)
    text(x+10,616,f'{val:+.3f}' if val!=0 else '0',8.2,'Reg',dim,True)
text(559,496,'Mean gap',8.2,'Bold',dim,True)
for i,(key,title) in enumerate([('ibm_dephased','IBM dephased'),('pilot','CPU pilot'),('exact_coherent','CPU exact coherent'),('sampled_swaps','CPU random swaps')]):
    row=D[key];v=row['mean_H_difference'];lo,hi=row['paired_stratified_bootstrap_95'];y=511+i*26
    color=teal if lo>0 else blue
    text(42,y+3.3,title,10.0,'Bold',ink)
    rule(y,fx(lo),fx(hi),color,1.7)
    for x in (lo,hi):box(fx(x)-.55,y-3,1.1,6,color)
    c.setFillColor(HexColor(color));c.circle(fx(v),792-y,3.35,stroke=0,fill=1)
    text(559,y+3.3,f'{v:+.5f}',10.1,'Bold',color,True)
para(637,'Dots show paired mean differences. Lines give exploratory 95% bootstrap intervals from 10,000 resamples within the four populations. Positive gaps favor the comparator. Intervals describe variation across these datasets and do not account for device drift or multiple comparisons.',sz=10.2,lead=13.5,col=dim)
box(42,686,528,52,mint)
para(705,'Coherence won 8 comparisons, lost 13 and tied 3 against dephasing. The mean difference was +0.00150, with a 95% interval from −0.00104 to +0.00391. This leaves the sign uncertain.',width=503,x=54,sz=10.8,lead=14.5,font='Bold',col=teal)
foot(1)
header(2,'What the hardware run measured')
para(109,'The controller used the same classical pilot and split-sample Walsh features for both circuits. Seven qubits encoded the feature angles. Each circuit used 27 pair exchanges over nine layers, compiled to 132 CZ gates at depth 269 on the same seven physical qubits.',sz=10.9,lead=14.6)
para(164,'For each input, the coherent job repeated one setting 64 times. The dephased job drew new random Z masks before each layer on every shot. All 3,200 seven-bit words were retained. A second retrieval by job ID reproduced every word in its original order.',sz=10.9,lead=14.6)
text(42,225,'Client timing from observations to decoded density',14.5,'Heavy',navy)
rows=[['Stage, seconds','Coherent','Dephased']]
for k,label in [('encoding_and_masks','Data encoding and phase masks'),('template_compile_and_bind','Circuit construction, routing and parameter binding'),('route_check','Check compiled circuit probabilities'),('submit','Submit and receive job ID'),('wait_and_download','Wait for completion and download measurements'),('readout_and_decode','Unpack readout and decode density'),('total','Total elapsed time')]:
    rows.append([label]+[f"{r['seconds'][k]:.5f}" for r in (a,b)])
table(237,rows,[51,459,559],19.7,{7:mint},10.0)
para(414,'The jobs took 23.394 s from the first encoding to the final decode, including a 0.978 s gap. Shared connection and device discovery added 6.348 s, for about 29.742 s overall. CPU times are medians of 11 warm batches. Data generation, imports, scoring and file export are excluded.',sz=10.25,lead=13.7)
para(466,'IBM recorded 1.599 s and 1.061 s before the running state, then 7.351 s and 6.954 s in that state. It charged 3 and 4 QPU seconds, respectively. These times overlap the client totals. One job per method in fixed order cannot establish a general runtime ratio.',sz=10.25,lead=13.7)
text(42,523,'Mean Hellinger distance by population',14.5,'Heavy',navy)
rows=[['Population','Coherent','Dephased','CPU swaps','Half-count']]
for k,label in [('uniform','Uniform'),('product','Independent coordinates'),('parity','Three-way parity'),('cluster','Two clusters')]:
    rows.append([label]+[format(m[t]['mean_H_by_law'][k],'.5f') for t in ['ibm_coherent','ibm_dephased','sampled_swaps','half_count']])
table(534,rows,[51,303,387,475,559],18.6,{},9.8)
para(645,'Each density was constant within eight equal-volume octants. We used H = ‖√p − √q‖₂ / √2 on their probability masses. For the archived input, mean excitation count rose from the ideal 1.564 to 2.063 and 2.109. The discrepancy warrants a noise study before scaling up.',sz=10.2,lead=13.7)
rule(694)
for i,(label,r) in enumerate([('Coherent',a),('Dephased',b)]):
    y=712+17*i
    text(42,y,label,9.5,'Bold',dim)
    text(135,y,r['job_id'],9.0,'Code',navy)
    text(570,y,'DONE    /    1,600 shots    /    '+r['ibm']['timestamps']['created'][11:19]+' UTC',9,'Bold',teal,True)
foot(2)
c.save()
