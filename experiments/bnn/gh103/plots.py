"""Portable UTF-8 vector plots. Use stable ordering, no web fonts, IDs or creation dates."""
from html import escape
from .stats import count, finite, selected, transitions

INK = '#162f44'
GRAY = '#687c8b'
RULE = '#d7e2e7'
BLUE = '#2466a3'
RED = '#ba4938'
GREEN = '#00816c'
GOLD = '#9b6415'
PLUM = '#914e99'


def fmt(v,n=2):
    return f'{v:.{n}f}' if finite(v) else '—'


class Canvas:
    def __init__(self, title, subtitle, height, width=1280):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>',
            '<style>text{font-family:"Segoe UI","Microsoft YaHei","Noto Sans CJK SC",sans-serif;'
            'font-variant-numeric:tabular-nums}</style>',
            '<rect width="100%" height="100%" fill="white"/>']
        self.text(30,40,title,26,weight=700)
        self.text(30,72,subtitle,16,GRAY)

    def text(self,x,y,s,size=15,color=INK,align='start',weight=400):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" '
                          f'font-weight="{weight}" font-size="{size}" fill="{color}">{escape(str(s))}</text>')

    def line(self,x,y,u,v,color=RULE,w=1,dash=False):
        style = 'stroke-dasharray="4 3"' if dash else ''
        self.parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                          f'stroke="{color}" stroke-width="{w}" {style}/>')

    def dot(self,x,y,color,r=4):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def save(self,path):
        path.write_text('\n'.join([*self.parts,'</svg>','']), encoding='utf8', newline='\n')


def domain(values):
    x = [v for v in values if finite(v)]
    return min([0,*x]), max([.001,*x])


def thresholds(out, pairs):
    rows = sorted(selected(pairs,group='1'),key=lambda p:p.get('abs_tau0') or 0)
    c = Canvas('01   初值绝对值与正负两端的结局',
               '按原始阈值绝对值排序。蓝点为负端，橙点为正端，黑线连接同一随机流。共同均值使用 4,096 抽。',965)
    for x,s in ((30,'启动'),(115,'|μτ|'),(230,'负 → 正'),(335,'负端 / 正端 c₃₇₅'),(805,'负端 / 正端 R²')):
        c.text(x,112,s,16,weight=700)
    for i,row in enumerate(rows):
        y = 151+i*25
        c.line(30,y+9,1240,y+9)
        c.text(30,y,row['run_seed'])
        c.text(115,y,fmt(row['abs_tau0'],5))
        c.text(235,y,row.get('sign_transition','—'))
    for x,key in ((335,'c375'),(805,'r2')):
        lo,hi = domain(p.get(s+key) for p in rows for s in ('neg_','pos_'))
        place = lambda v:x+315*(v-lo)/(hi-lo)
        for v in sorted({lo,0,hi}):
            c.line(place(v),134,place(v),762,GRAY if v==0 else RULE,1,True)
        c.text(x,131,fmt(lo,3),12,GRAY)
        c.text(x+315,131,fmt(hi,3),12,GRAY,'end')
        c.text(x+376,131,'正减负',13,GRAY,'middle')
        for i,p in enumerate(rows):
            y = 146+i*25
            a,b = p.get('neg_'+key),p.get('pos_'+key)
            if finite(a) and finite(b):
                c.line(place(a),y-2,place(b),y+2,INK,1.3)
            for v,dy,col in ((a,-2,BLUE),(b,2,RED)):
                if finite(v):
                    c.dot(place(v),y+dy,col,3.6)
            c.text(x+376,y+5,fmt(p.get('pos_minus_neg_'+key),3),14,INK,'middle')
    c.text(30,803,'横轴按初值绝对值连续排列',17,weight=700)
    high = domain(p['abs_tau0'] for p in rows)[1]
    for j,lab in enumerate(('正胜负败','两端相同','负胜正败')):
        y = 833+j*36
        c.text(30,y+4,lab)
        c.line(170,y,1240,y)
    for p in rows:
        if p.get('oriented'):
            diff = p['pos_minus_neg_corrected']
            c.dot(170+1070*p['abs_tau0']/high,869-36*diff,RED if diff>0 else BLUE if diff<0 else GRAY,5)
    c.text(170,936,'0',14,GRAY)
    c.text(1240,936,fmt(high,4),14,GRAY,'end')
    c.save(out/'thresholds.svg')


def common(out, dynamics):
    block = [r for r in selected(dynamics,readout='natural',draws=64) if r['step']<=400
             and r['group'] in ('prefix','1','2A','2B')]
    seeds = sorted({r['run_seed'] for r in block})
    c = Canvas('02   共同方向如何分化 · 每格一条原始随机流',
               '64 抽，圆点为 4,096 抽。各格纵轴相同，中心横线为零。虚线从左到右标记 225、375 和 376 步，释放后横轴放大。',1220)
    lines = (('prefix','base_c','基底',GRAY),('prefix','flow_c','原前缀 Flow',BLUE),
             ('1','flow_c','初值取反',GREEN),('2A','flow_c','2A 平移前',GOLD),
             ('2A','c','2A 平移后',RED),('2B','effective_c','2B 有效值',PLUM))
    for j,(_,_,label,col) in enumerate(lines):
        x = 30+172*j
        c.line(x,108,x+22,108,col,3)
        c.text(x+28,113,label,15,col)
    scale = max([.001,*(abs(v) for r in block for g,k,_,_ in lines if g==r['group']
                          for v in (r.get('x_'+k),r.get('high_x_'+k)) if finite(v))])
    c.text(1245,113,'± '+fmt(scale,3),15,GRAY,'end')
    for i,seed in enumerate(seeds):
        x,y = 30+i%5*250,160+i//5*208
        c.text(x,y,seed,16,weight=700)
        sub = selected(block,run_seed=seed)
        xx = lambda s:x+(142*s/375 if s<=375 else 150+72*(s-376)/24)
        yy = lambda v:y+85-68*v/scale
        for s in (225,375,376):
            c.line(xx(s),y+12,xx(s),y+161,RULE,1.3,True)
        c.line(x,yy(0),x+222,yy(0),GRAY)
        for s in (0,225,400):
            c.text(xx(s),y+177,s,12,GRAY,'middle')
        for g,k,_,color in lines:
            prev = None
            for r in sorted(selected(sub,group=g),key=lambda row:row['step']):
                v,high = r.get('x_'+k),r.get('high_x_'+k)
                if not finite(v):
                    prev = None
                    continue
                point = xx(r['step']), yy(v)
                if prev:
                    c.line(*prev,*point,color,1.6)
                if finite(high):
                    c.dot(point[0],yy(high),color,3)
                prev = point
    c.save(out/'common.svg')


def release(out,tables):
    pairs = tables['paired.csv']
    immediate = selected(tables['immediate.csv'],group='2B',available=True)
    c = Canvas('03   释放前同抽读出与继续训练后的代价',
               '上图每行一条流。蓝点为原始 64 抽，紫点为相同抽样的 0.05 门，金点为独立 4,096 抽的原门。末列为 B 预测变化的均方根。',1010)
    by = {r['run_seed']:r for r in selected(pairs,group='2B')}
    c.text(30,119,'启动',16,weight=700)
    for i,row in enumerate(immediate):
        y = 153+i*22
        c.text(30,y,row['run_seed'])
        c.line(30,y+6,1240,y+6)
        c.text(1190,y,fmt(row['pred_rmse'],4),14,INK,'middle')
    c.text(1190,119,'预测差',16,INK,'middle',700)
    for j,(k,lab) in enumerate((('pip','PIP 均值'),('x_amp','平均幅度'),('x_pip_n','入选数'),('path_rate','通路比例'))):
        x = 116+250*j
        _,hi = domain(row[label+'_'+k] for row in immediate for label in ('before','after'))
        if k in ('x_pip_n','path_rate'):
            hi = 200 if k == 'x_pip_n' else 1
        c.text(x,115,lab,16,weight=700)
        c.text(x,132,0,12,GRAY)
        c.text(x+211,132,fmt(hi,0 if k=='x_pip_n' else 3),12,GRAY,'end')
        for i,r in enumerate(immediate):
            y = 148+i*22
            a,b = (x+211*r[p+'_'+k]/hi for p in ('before','after'))
            c.line(a,y-2,b,y+2,INK)
            c.dot(a,y-2,BLUE,3.5)
            c.dot(b,y+2,PLUM,3.5)
            v = by[r['run_seed']].get('ref_inputs375_high')
            if k=='x_pip_n' and finite(v):
                c.dot(x+211*v/hi,y,GOLD,3)
    c.text(30,737,'末步与旧 L1 配对 · 成败转移使用严格配对，结构代价使用各组全体',19,weight=700)
    for i,label in enumerate(('组','配对','败→胜','胜→败','双胜','双败','输入全选','整网全选','空选','断路','近常数','负分')):
        c.text(64+102*i,778,label,15,GRAY,'middle')
    for i,g in enumerate(('L1','2A','2B')):
        rows = selected(tables['reference.csv']+tables['runs.csv'],group=g)
        t = transitions(selected(pairs,group=g))
        values = [g]+([t[k] for k in ('paired','gain','loss','both','neither')] if g!='L1' else ['—']*5)
        values += [f'{count(rows,k)}/{len(rows)}' for k in ('all_input','full_open','empty','no_route','b_near_constant','negative')]
        y = 817+i*48
        c.line(30,y+12,1240,y+12)
        for j,v in enumerate(values):
            c.text(64+102*j,y,v,17,(BLUE,RED,PLUM)[i],'middle',600)
    c.text(30,971,'同抽入选数变化可能来自 PIP 跨过 0.5。请结合预测差和末步配对变化判断。',16,GRAY)
    c.save(out/'release.svg')


def transfer(out,tables):
    rows = tables['runs.csv']
    past = selected(tables['reference.csv'],group='H2')
    c = Canvas('04   H2 的数据与随机流迁移',
               '左侧为来源数据，右侧为 9320。✓ 为主成功，× 为失败。交互分严格超过 0.5 时用绿色标记。原 9320 五次单列。',1210)
    def panel(x,y,r):
        if not r:
            return
        c.text(x,y,'✓' if r['corrected'] else '×',18,GREEN if r['corrected'] else RED,'middle',700)
        for dx,k in zip((75,151,230,326,422),('r2','K','r2_int_5_6','r2_int_7_8','r2_int_9_10'),strict=True):
            v = r.get(k)
            col = GREEN if k.startswith('r2_int') and finite(v) and v>.5 else INK
            c.text(x+dx,y,fmt(v,0 if k=='K' else 3),15,col,'middle')
    def heading(x,y):
        for dx,k in zip((0,75,151,230,326,422),('主','R²','K','5–6','7–8','9–10'),strict=True):
            c.text(x+dx,y,k,15,GRAY,'middle',600)
    c.text(30,113,'数据 / 流',15,GRAY)
    for x in (211,778):
        heading(x,113)
    lookup = {r['run_seed']:r for r in past}
    for i,r in enumerate(selected(rows,group='3A')):
        y = 147+26*i
        c.text(30,y,f"{r['source_data_seed']} / {r['run_seed']}")
        panel(211,y,lookup.get(r['run_seed']))
        c.text(704,y,'→',18,BLUE,'middle')
        panel(778,y,r)
        c.line(30,y+7,1240,y+7,GRAY if i%5==4 else RULE)
    c.text(30,704,'9320 的原五次',18,weight=700)
    for i,r in enumerate(selected(past,target_data_seed=9320)):
        y = 737+26*i
        c.text(30,y,r['run_seed'])
        panel(211,y,r)
    c.text(750,742,'同一 R² 可能对应不同的交互恢复。',17,BLUE)
    c.text(750,781,'9325、9329 根据历史高分定向选出。',17,BLUE)
    c.text(750,820,'下表 9320 行沿用原结果。',17,BLUE)
    c.text(30,899,'两条高分流在五份数据上的结果',19,weight=700)
    for x,seed in ((211,9325),(778,9329)):
        c.text(x+205,936,seed,18,BLUE,'middle',700)
        heading(x,967)
        for i,target in enumerate((9300,9310,9320,9330,9340)):
            y = 1006+i*37
            if seed==9325:
                c.text(30,y,target,16,BLUE if target==9320 else INK)
                c.line(30,y+10,1240,y+10)
            cell = selected(past if target==9320 else selected(rows,group='3B'),
                            run_seed=seed,target_data_seed=target)
            if cell:
                panel(x,y,cell[0])
    c.save(out/'transfer.svg')


def render(out,tables):
    thresholds(out,tables['paired.csv'])
    common(out,tables['dynamics.csv.gz'])
    release(out,tables)
    transfer(out,tables)
