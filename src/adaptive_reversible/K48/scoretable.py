from pathlib import Path
import numpy as np
import json
def load(n):return json.loads(Path(n+'.json').read_text())
d=load('run');s=load('scores');x=s['scores'];i=load('ideal');m=load('geometric')
b=s['monte_carlo'];tm=s['timing'];check=load('readback');dg=s['diagnostics']
names={'quantum':'Kingston, projected','raw':'Kingston, raw','empirical':'Histogram','bic':'Graph BIC','bayes':'Bayesian graph average','median':'Posterior median'}
keys=('empirical','bic','bayes')
best=min(keys,key=lambda k:x[k]['H']['mean'])
val=lambda k:x[k]['H']['mean']
rows=s['rows']
lines=[]
put=lines.append
def write(fn):
 Path(fn).write_text('\n'.join(lines)+'\n')
 lines.clear()
def row(*args):put(' & '.join(map(str,args))+r' \\')
for k in ['quantum','raw']+list(keys):
 row(names[k],f"{val(k):.6f}", f"{1e6*x[k]['H2']:.2f}", '%d/48'%x[k]['quantum_wins'] if k in keys else '---',f"{i['first'][k]['first_process_s']:.3f}" if k in keys else (f"{tm['elapsed_s']:.2f}" if k=='quantum' else 'shared'))
write('primary.tex')
for k in keys:
 low,hi=x[k]['q_minus_interval']
 row(names[k],f"{x[k]['mean_q_minus']*1e3:+.3f}",f'[{1e3*low:+.3f}, {1e3*hi:+.3f}]',f"{b[k]['mean']:.6f}",str(b[k]['quantum_lower_mean'])+'/512')
write('intervals.tex')
for e,n in [('none','No edge'),('0-1','Edge 0--1'),('1-2','Edge 1--2')]:
 u=[r for r in rows if r['edge']==e]
 row(n,*[f"{x[k]['strata'][e]:.6f}" for k in ['quantum','bic','bayes']],str(sum(r['quantum']<r[best] for r in u))+'/16')
write('strata.tex')
for k in keys:
 t=i['median'][k]
 row(names[k],*[f'{t[h]*1000:.3f}' for h in ['source_s','read_hist_s','fit_and_output_s','warm_total_s']])
write('classictime.tex')
for k,label in [('scout','Public scout'),('pilot','Graph and pilot'),('refine','Refinement')]:
 r=d['jobs'][k]
 row(label,r['job'],f"{check[k]['rounds']:,}",f"{r['charge']:.0f}",f"{r['wall_s']:.2f}")
write('ibmtime.tex')
for k in keys:
 row(names[k],f"{val(k):.6f}",f"{val('direct_'+k):.6f}",'%d/48'%x['direct_'+k]['quantum_wins'])
write('directtable.tex')
# Scatter, both axes in thousandths of H.
pairs=[(r[best]*1000,r['quantum']*1000,r['edge']) for r in rows]
L=2*int(np.ceil(max(max(u,v) for u,v,e in pairs)/2+.09))
put(r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small\sffamily,text=ink]')
put(r'\fill[mist] (0,0) -- (6.15,0) -- (6.15,6.15) -- cycle;')
for j in range(0,L+1,2 if L<14 else 4):
 a=j*6.15/L
 put(rf'\draw[line] ({a},0)--({a},6.15) (0,{a})--(6.15,{a});')
 put(rf'\node[anchor=north] at ({a},-.02) {{{j}}};\node[anchor=east] at (-.05,{a}) {{{j}}};')
put(r'\draw[ink] (0,6.15)--(0,0)--(6.15,0);\draw[muted,dashed] (0,0)--(6.15,6.15);')
for u,v,e in pairs:
 color={'none':'teal','0-1':'blue','1-2':'rust'}[e]
 put(rf'\filldraw[fill={color},draw=white,line width=.22pt] ({u*6.15/L},{v*6.15/L}) circle (.081);')
put(r'\node[rotate=90] at (-.92,3.07) {Kingston $H$ $\\times 10^3$};'.replace('\\\\times','\\times'))
put(r'\node at (3.075,-.78) {'+names[best]+r' $H$ $\times 10^3$};')
put(r'\node[anchor=west,font=\sffamily\bfseries\large] at (7.00,5.78) {One dot per source};')
for j,(e,l,c) in enumerate([('none','No edge','teal'),('0-1','Edge 0--1','blue'),('1-2','Edge 1--2','rust')]):
 pos=4.99-.59*j
 put(rf'\fill[{c}] (7.25,{pos}) circle (.085);\node[anchor=west] at (7.48,{pos}) {{{l}}};')
put(r'\node[anchor=north west,text width=6.25cm,align=left] at (7.02,3.18) {The diagonal marks equal error. Dots in the shaded region are wins for Kingston. Both axes use the same scale.};')
put(r'\node[anchor=west,text=teal,font=\sffamily\bfseries\Large] at (7.03,1.08) {'+str(x[best]['quantum_wins'])+r' of 48};')
put(r'\node[anchor=west] at (7.03,.48) {sources favored Kingston.};\end{tikzpicture}')
write('paired.tex')
print('comparison',best,'scale',L)
