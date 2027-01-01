"""Small paired views for the GH175 development grid."""
from ..gh103.plots import Canvas, fmt, INK, BLUE, GREEN, RED, GRAY, PLUM, GOLD
from . import design as d, stats as s


def _factorial(out,overview,chosen,pilot):
    names=d.NEW if pilot else [n for trio in s.SCALES for n in trio]
    seeds=[d.PILOT] if pilot else d.CONFIRM
    colors=(BLUE, GREEN, GOLD, PLUM, RED)
    c=Canvas('01   各配置的 A 胜者在 B 上的表现',
             '灰线连接同一配置中的最小值与最大值。彩色点代表不同数据，黑色短线是完整五份均值。'
             if not pilot else '预检单次读出，未纳入正式比较。',200+len(names)*42)
    values=[x['r2'] for x in chosen if s.finite(x.get('r2'))]
    lo=min(values+[.75])-.01
    hi=max(values+[.90])+.01
    def x(v):
        return 340+545*(v-lo)/(hi-lo)
    for i,seed in enumerate(seeds):
        c.dot(353+i*100,104,colors[i],5)
        c.text(367+i*100,109,seed)
    for k,title in [(30,'配置'),(101,'初值'),(177,'比值'),(245,'门槛'),(936,'均值'),(1030,'成功次数'),(1160,'平均 H')]:
        c.text(k,143,title,15,weight=650)
    for i in range(6):
        v=lo+i*(hi-lo)/5
        c.text(x(v),143,fmt(v,3),13,GRAY,'middle')
        c.line(x(v),154,x(v),157+len(names)*42,dash=True)
    for i,n in enumerate(names):
        a,ratio,b=d.FACTORS[n]
        y=178+i*42
        r=overview[n]
        if not i%3 and not pilot:
            c.line(30,y-22,1240,y-22)
        c.text(30,y+5,n,17,BLUE if n in d.NEW else INK,weight=700)
        c.text(101,y+5,'A5' if a else '原始')
        c.text(177,y+5,ratio)
        c.text(245,y+5,fmt(b))
        vs={r['data_seed']:r['r2'] for r in chosen if r['name']==n and s.finite(r.get('r2'))}
        if vs:
            c.line(x(min(vs.values())),y,x(max(vs.values())),y,GRAY,1.5)
        for j,seed in enumerate(seeds):
            if seed in vs:
                c.dot(x(vs[seed]),y+(j-2)*4 if not pilot else y,colors[j],4.5)
        mean=r['chosen_r2_mean']
        if s.finite(mean):
            c.line(x(mean),y-14,x(mean),y+14,INK,3)
        c.text(936,y+5,fmt(mean,5),15,weight=650)
        c.text(1030,y+5,f"{r['corrected']}/{r['planned']}")
        c.text(1160,y+5,fmt(r['chosen_hidden_paths_mean'],1))
    c.save(out/'factorial.svg')


def _retention(out,tables,pilot):
    if pilot:
        c=Canvas('02   预检不构造历史分组','压缩步数只验证分叉、读出、选模和重放。',125)
        c.save(out/'retention.svg')
        return
    groups=('original','rescued','remaining')
    rows=tables['cohorts.csv']
    seeds=[[r['run_seed'] for r in rows if r['name']=='L1' and r['cohort_history']==g] for g in groups]
    c=Canvas('02   固定启动身份后，成功能否保留',
             '每列一个原始 run_seed。青色为主成功，灰色为未成功，红色为缺失。点内数字是恢复的交互数 K。',675)
    x=85
    for label,ns in zip(('L1 成功','A5 新增成功','其余'),seeds,strict=True):
        c.text(x-12,112,label,16,weight=650)
        for seed in ns:
            c.text(x,146,seed,13,GRAY,'middle')
            x+=44
        x+=26
    index={(r['name'],r['run_seed']):r for r in rows}
    for i,name in enumerate(d.ALL):
        y=182+i*40
        c.line(30,y+19,1245,y+19)
        c.text(29,y+5,name,16,weight=650)
        x=85
        for ns in seeds:
            for seed in ns:
                r=index[name,seed]
                missing=not s.finite(r['r2']) or r.get('failure_type')=='missing_structure'
                color=RED if missing else GREEN if r['corrected'] else '#e2e8ec'
                c.dot(x,y,color,14)
                c.text(x,y+5,fmt(r['K'],0),14,'white' if missing or r['corrected'] else GRAY,'middle',600)
                x+=44
            x+=26
    c.save(out/'retention.svg')


def render(out,tables,pilot=False):
    overview={r['name']:r for r in tables['overview.csv']}
    _factorial(out,overview,tables['choices.csv'],pilot)
    _retention(out,tables,pilot)
