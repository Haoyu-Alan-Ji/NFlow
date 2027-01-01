"""Small deterministic vector figures. No interpolation across missing observations."""
from ..gh103.plots import Canvas, INK, BLUE, RED, GREEN, GOLD, GRAY, RULE, PLUM, fmt
from .stats import finite, avg
from . import design as d


def _limits(rows,field,extra=()):
    x=[v for v in [*(r.get(field) for r in rows),*extra] if finite(v)]
    if not x:
        return 0.,1.
    pad=max((max(x)-min(x))*.12,.01)
    return min(x)-pad,max(x)+pad


def _axis(c,x,y,w,h,lo,hi,title):
    c.text(x,y-19,title,16,weight=600)
    for i in range(5):
        v=y+i*h/4
        c.text(x-10,v+5,fmt(hi-i*(hi-lo)/4,0 if hi-lo>10 else 3),13,GRAY,'end')
        c.line(x,v,x+w,v)
    return lambda z:y+h*(hi-z)/(hi-lo)


def initialization(out,rows,runs):
    c=Canvas('A   输入阈值的初始变分均值','各点对应一个启动。短竖线标均值，灰虚线为零。A1 由旧轨迹事后重组。',580)
    b=[r for r in rows if r['group'] in ('L1','A')]
    lo,hi=_limits(runs,'tau0',(0.,))
    sx=lambda v:125+440*(v-lo)/(hi-lo)
    for x,label in ((30,'设置'),(125,'初始位置'),(610,'正值比例'),(800,'主成功'),(987,'五选一平均 R²')):
        c.text(x,126,label,16,weight=600)
    c.line(sx(0),145,sx(0),495,GRAY,1,True)
    for v in (lo,0.,hi):
        if v and abs(sx(v)-sx(0))<50:
            continue
        c.text(sx(v),524,fmt(v,3),14,GRAY,'middle')
    left,right=_limits(b,'chosen_r2_mean')
    for i,r in enumerate(b):
        y=168+60*i
        name=r['name']
        color=INK if name=='L1' else GOLD if name=='A1' else GREEN
        c.line(30,y+29,1240,y+29)
        c.text(30,y+5,name+('*' if name=='A1' else ''),17,color,weight=700)
        for j,v in enumerate(a['tau0'] for a in runs if a['name']==name):
            if finite(v):
                c.dot(sx(v),y+(j%5-2)*5,color,3)
        if finite(r['tau0_mean']):
            x=sx(r['tau0_mean'])
            c.line(x,y-17,x,y+17,RED,3)
        for start,v,m,text in ((610,r['positive'],r['tau0_n'],fmt(r['positive_rate']*100,0)+'%' if r['tau0_n'] else '—'),
                               (800,r['corrected'],r['planned'],str(r['corrected'])+'/'+str(r['planned']))):
            c.line(start,y,start+91,y,RULE,9)
            if m:
                c.line(start,y,start+91*v/m,y,color,9)
            c.text(start+102,y+5,text,15)
        value=r['chosen_r2_mean']
        if finite(value):
            c.line(987,y,1145,y,RULE,2)
            c.dot(987+158*(value-left)/(right-left),y,color,6)
        c.text(1160,y+5,fmt(value,4),16,color)
    c.text(987,524,fmt(left,3)+'                         '+fmt(right,3),14,GRAY)
    c.save(out/'initialization.svg')


def learning_rates(out,rows,dynamics):
    c=Canvas('B   相同步长比在两个尺度上的表现','横轴为 Base / MADE。蓝色 MADE 2×10⁻⁵，红色 1×10⁻⁵。点间连线仅用于比较。',855)
    b=[r for r in rows if r['group'] in ('L1','B')]
    for offset,field,title in ((78,'chosen_r2_mean','五选一平均 R²'),(704,'corrected','主成功数')):
        x=lambda v:offset+35+450*(v-6)/24
        lo,hi=_limits(b,field) if field=='chosen_r2_mean' else (0,25 if any(r['planned']==25 for r in b) else 1)
        y=_axis(c,offset,146,520,205,lo,hi,title)
        for tick in (6,10,12,15,20,30):
            c.text(x(tick),374,tick,14,GRAY,'middle')
        for rate,col,dy in ((2e-5,BLUE,-10),(1e-5,RED,21)):
            prev=None
            for r in sorted((t for t in b if t['made_lr']==rate),key=lambda a:a['ratio']):
                if not finite(r[field]):
                    prev=None
                    continue
                at=x(r['ratio']),y(r[field])
                if prev:
                    c.line(*prev,*at,col,2)
                c.dot(*at,col,5)
                c.text(at[0],at[1]+dy,r['name'],13,col,'middle',600)
                prev=at
    c.text(30,432,'释放后的共同方向、输入全选与实际位移',18,weight=700)
    c.text(30,461,'共同方向用 4096 抽，列出 Flow 均值。全选按 64 抽 PIP 计算。梯度与位移为第 376 步的参数 RMS。',15,GRAY)
    pos=(35,122,215,308,402,493,598,738,880,1050)
    for x,h in zip(pos,('设置','比值','c₀','c₂₂₅','c₃₇₅','c₄₀₀','400 全选','Base 梯度','MADE 梯度','位移 Base / MADE')):
        c.text(x,508,h,15,weight=600)
    for i,r in enumerate(sorted(b,key=lambda a:(-a['made_lr'],a['ratio']))):
        block=[z for z in dynamics if z['name']==r['name'] and z['draws']==64]
        at=lambda s:[v for v in block if v['step']==s]
        rms=lambda k:format(avg(at(376),k),'.2g') if finite(avg(at(376),k)) else '—'
        values=[r['name'],fmt(r['ratio'],0),*(fmt(avg(at(s),'high_x_flow_c'),3) for s in (0,225,375,400)),
                str(sum(v['x_pip_n']==200 for v in at(400)))+'/'+str(len(at(400))),
                rms('base_grad_rms'),rms('made_grad_rms'),rms('base_update_rms')+' / '+rms('made_update_rms')]
        for x,v in zip(pos,values):
            c.text(x,545+35*i,v,15,BLUE if r['made_lr']==2e-5 else RED)
    c.save(out/'learning_rates.svg')


def cutoffs(out,rows,details):
    c=Canvas('C   有符号门槛、函数恢复与隐藏路径','按门槛升序排列，等距显示。彩点为每份数据的胜者，黑色为等权均值。C5 沿用 GH103。',815)
    b=sorted((r for r in rows if r['group'] in ('C','L1')),key=lambda r:r['cutoff'])
    x=lambda i:155+1050*i/max(1,len(b)-1)
    idx={(w['name'],w['data_seed']):w for w in details}
    colors=(BLUE,GREEN,RED,PLUM,GOLD)
    for j,(s,col) in enumerate(zip(d.CONFIRM,colors)):
        c.dot(342+135*j,107,col,4)
        c.text(354+135*j,113,s,15,col)
    for top,field,key,title in ((170,'r2','chosen_r2_mean','胜者信号 R²'),(500,'hidden_paths','chosen_hidden_paths_mean','同抽隐藏路径数')):
        lo,hi=_limits([v for v in details if v['group'] in ('C','L1')],field)
        y=_axis(c,84,top,1160,204,lo,hi,title)
        prev=None
        for i,r in enumerate(b):
            if r['name']=='L1':
                c.line(x(i),top,x(i),top+204,GRAY,1,True)
            for j,(s,col) in enumerate(zip(d.CONFIRM,colors)):
                v=idx.get((r['name'],s),{}).get(field)
                if finite(v):
                    c.dot(x(i)+(j-2)*9,y(v),col,4)
            v=r[key]
            if finite(v):
                if prev:
                    c.line(*prev,x(i),y(v),INK,2)
                c.dot(x(i),y(v),INK,6)
                prev=x(i),y(v)
            else:
                prev=None
            c.text(x(i),top+230,fmt(v,4 if field=='r2' else 1),15,INK,'middle',600)
            c.text(x(i),top+255,r['name']+'   '+fmt(r['cutoff']),15,GRAY,'middle')
    c.save(out/'cutoffs.svg')


def render(out,tables):
    rows=tables['overview.csv']
    initialization(out,rows,tables['runs.csv'])
    learning_rates(out,rows,tables['dynamics.csv.gz'])
    cutoffs(out,rows,tables['by_data.csv'])
