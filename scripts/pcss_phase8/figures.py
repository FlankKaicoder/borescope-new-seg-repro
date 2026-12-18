"""Standalone Phase 8 figures from locked MASTER endpoints and paired source-group estimates."""
import json
import io
import math
from statistics import mean
import sys
from pathlib import Path
from tools.exp18.common import require,sha256
from .paired import BASE,OUT,DEST,read,csv_read,csv_write,save_once,summarize,directory
from .evaluate import save

GROUPS=[
    ('DINO 预置前缀','P7-B02','P7-R01'),('COCO 原生','P8-A01','P8-A02'),
    ('DINO 后纯微调','P7-F01','P7-F03'),('COCO 后纯微调','P8-A03','P8-A04'),
    ('DINO 后阶段 SupCon','P7-F02','P7-F04'),
    ('Polygon SupCon','P8-B01','P8-B02'),('Box SupCon','P8-C01','P8-C02')]
LABELS=['DINO 减 COCO','各自选点后纯微调，DINO 减 COCO','Polygon 减原生','Box 减原生','Polygon 减 Box']
METRICS=['best','last','tail','no_tip']


def assemble(d,preview):
    rows=[]
    curves=[]
    groups=GROUPS[:5] if preview else GROUPS
    for label,*pair in groups:
        for seed,tag in zip((42,142),pair,strict=True):
            if tag in ('P7-F02','P7-F04'):
                path=DEST/tag[3:]/'aps.csv'
                require(read(OUT/'evaluation'/(tag[3:]+'.json'))['status']=='PASS_H4_AP','stage reference')
            else:
                path=directory(tag)/'aps.csv'
            a=summarize(path)
            tr=a.pop('trace')
            rows.append(dict(method=label,arm=tag,seed=seed,horizon=max(tr),**a))
            curves.extend(dict(method=label,arm=tag,seed=seed,epoch=e,ap=v) for e,v in tr.items())
    effects=[]
    for i,label in enumerate(LABELS[:2] if preview else LABELS,1):
        key=f'K{i}'
        base=OUT/'paired'/key
        s=read(base/'SUMMARY.json')
        require(all(sha256(base/(f+'.csv'))==h for f,h in s['files'].items()),'paired seals')
        b,=[r for r in csv_read(base/'groups.csv') if r['endpoint']=='best' and r['domain']=='mask'
           and r['label']=='macro7' and r['metric']=='AP50_95']
        p=s['paired_pp']
        require(int(b['valid'])==1740 and abs(float(b['observed_pp'])-s['mean_pp']['best'])<=1e-12,
                'paired confidence')
        effects.append(dict(key=key,contrast=label,seed42=p['42']['best'],seed142=p['142']['best'],
            **s['mean_pp'],low=float(b['low_pp']),high=float(b['high_pp']),loo_changes=int(b['loo_sign_changes'])))
    for name,data in [('matrix',rows),('curves',curves),('contrasts_pp',effects)]:
        csv_write(d/(name+'.csv'),data)
    return dict(results=rows,curves=curves,effects=effects)


def vector(d,data):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase import pdfmetrics as fm
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.colors import HexColor
    for font,name in [('main','msyh'),('bold','msyhbd')]:
        fm.registerFont(TTFont(font,'C:/Windows/Fonts/'+name+'.ttc',subfontIndex=0))
    ink='#142e45'
    dim='#465f73'
    line='#dae3e9'
    teal='#00776e'
    ochre='#a74a1c'
    paper='#f3f7f9'
    stream=io.BytesIO()
    c=Canvas(stream,pagesize=(900,565),invariant=1,pageCompression=1)
    c.setTitle('Phase 8 | 七类孔探缺陷实例分割')
    c.setAuthor('Phase 8')
    def txt(x,y,s,size=11,color=ink,strong=False,align='left'):
        c.setFillColor(HexColor(color))
        c.setFont('bold' if strong else 'main',size)
        f=dict(left=c.drawString,right=c.drawRightString,center=c.drawCentredString)[align]
        f(x,565-y,str(s))
    def link(x,y,u,v,col=line,w=1):
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(col))
        c.line(x,565-y,u,565-v)
    def dot(x,y,col,r):
        c.setFillColor(HexColor(col))
        c.circle(x,565-y,r,fill=1,stroke=0)
    def frame(n,title,note):
        txt(38,33,'PHASE 8    /    七类孔探缺陷实例分割',11,teal,True)
        txt(862,33,'MASTER     /     VAL     /     0'+str(n),10,dim,True,'right')
        txt(38,75,title,24,ink,True)
        txt(38,100,note,11,dim)
        link(38,511,862,511)
        txt(38,535,'154 张图像    /    296 个实例    /    89 个来源代理组    /    两个下游随机种子',10,dim)
        txt(862,535,'Mask AP50-95',10,teal,True,'right')
    frame(1,'同种子配对差与来源组敏感性','各自联合 Best 的七类 Mask AP 差，单位为百分点。正值代表左侧方法占优。区间仅描述固定种子下的来源组抽样变化。')
    e=data['effects']
    lim=max(1,math.ceil(max(abs(r[k]) for r in e for k in ('seed42','seed142','low','high'))))
    def axis(v):
        return 476+v*185/lim
    for i in (-1,-.5,0,.5,1):
        x=axis(i*lim)
        link(x,148,x,425,dim if i==0 else line,1.1 if i==0 else .6)
        txt(x,140,f'{i*lim:g}',10,dim,False,'center')
    txt(38,140,'比较方向',11,dim,True)
    for x,s,col in [(707,'42',teal),(768,'142',ochre),(857,'双种子均值',ink)]:
        txt(x,140,s,11,col,True,'right')
    for i,r in enumerate(e):
        y=171+54*i
        txt(38,y+4,r['key'],11,teal,True)
        txt(70,y+4,r['contrast'],10.5,ink,True)
        link(axis(r['low']),y,axis(r['high']),y,'#809bad',2.2)
        for side in ('low','high'):
            x=axis(r[side])
            link(x,y-4,x,y+4,'#809bad')
        dot(axis(r['seed42']),y-8,teal,3.5)
        dot(axis(r['seed142']),y+8,ochre,3.5)
        dot(axis(r['best']),y,ink,4.3)
        for x,k,col in [(707,'seed42',teal),(768,'seed142',ochre),(857,'best',ink)]:
            txt(x,y+4,f'{r[k]:+.3f}',11,col,k=='best','right')
        link(38,y+26,862,y+26,line,.55)
    txt(38,456,'横线为配对重抽的 2.5% 至 97.5% 分位数。2,000 次中 1,740 次包含全部七类。深色点为双种子均值。',11,dim)
    txt(38,480,'联合 Best 按 Box AP 与 Mask AP 之和选取，同分取较晚轮次。选点与比较使用同一验证集，存在选择偏差。',11,dim)
    c.showPage()
    frame(2,'不同训练流程的验证端点','每行给出两个种子的联合 Best 所在轮次和七类成绩，后四列为双种子均值，单位为 %。去 Tip 沿用七类选点。')
    for x,s in [(38,'训练流程'),(251,'日程'),(390,'Seed 42'),(512,'Seed 142'),(600,'Best'),(676,'Last'),(763,'末六点'),(856,'去 Tip')]:
        txt(x,139,s,11,dim,True,'left' if x==38 else 'right')
    for i in range(0,len(data['results']),2):
        a,b=data['results'][i:i+2]
        y=172+i*20
        if i%4==0:
            c.setFillColor(HexColor(paper))
            c.rect(34,565-y-13,831,36,fill=1,stroke=0)
        txt(38,y,a['method'],11,ink,True)
        txt(251,y,'H200' if a['horizon']==200 else 'F50',11,dim,False,'right')
        for x,z in [(390,a),(512,b)]:
            txt(x,y,f"E{z['best_epoch']:03}    {z['best']*100:.3f}",11,ink,False,'right')
        for x,k in zip((600,676,763,856),METRICS):
            txt(x,y,f'{50*(a[k]+b[k]):.3f}',11,teal if k=='best' else ink,k=='best','right')
    txt(38,460,'H200 为从 E000 开始的 200 轮训练。F50 从各自父模型的 MASTER 联合 Best 开始，表内轮次为局部时钟。',11,dim)
    txt(38,483,'阶段 SupCon 来自 Phase 7，仅作历史参照。跨日程差异同时包含起点和训练流程变化，不能归因于介入时机。',11,dim)
    c.showPage()
    c.save()
    pdf=d/'phase8.pdf'
    if pdf.exists():
        require(pdf.read_bytes()==stream.getvalue(),'vector output changed')
    else:
        save_once(pdf,stream.getvalue())
    import pymupdf
    with pymupdf.open(pdf) as f:
        require(len(f)==2 and all(not page.get_images() and '七类孔探缺陷' in page.get_text() for page in f),
                'embedded text and vector graphics')
        for i,page in enumerate(f,1):
            raster=page.get_pixmap(matrix=pymupdf.Matrix(2,2)).tobytes('png')
            p=d/f'phase8_{i}.png'
            if not p.exists():
                save_once(p,raster)
            require(p.read_bytes()==raster,'PNG identity')


def interactive(d,data):
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase 8 · 验证记录</title>
<style>
body{margin:auto;padding:30px 4%;max-width:1100px;font:16px/1.6 "Microsoft YaHei",sans-serif;color:#142e45}
h1{font-size:clamp(22px,3vw,35px);margin:0}h2{font-size:20px;margin-top:2em}p{color:#465f73}
header{font-weight:bold;letter-spacing:2px;color:#00776e}select{padding:6px 10px;font:inherit;color:#142e45}
label{display:inline-block;margin:0 25px 10px 0}section{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:9px;border-bottom:1px solid #dae3e9}th:first-child,td:first-child{text-align:left}
th{background:#f3f7f9}svg{width:100%;min-width:665px}svg text{font:14px 'Microsoft YaHei',sans-serif;fill:#465f73}
</style><header>PHASE 8　 /　 MASTER　 /　 VAL</header>
<h1>七类孔探缺陷实例分割</h1><p>154 张验证图像，296 个实例，89 个来源代理组。此页可离线查看，全部数值来自已冻结的评价结果。</p>
<h2>配对差与同轮轨迹</h2><label>比较 <select id="pair"></select></label>
<label>种子 <select id="seed"><option>42</option><option>142</option></select></label>
<p id="legend"></p><section><svg viewBox="0 0 880 310" id="plot" aria-label="同轮七类 Mask AP 曲线"></svg></section>
<p id="details" aria-live="polite"></p>
<section id="effects"></section>
<p>差值单位为百分点。95% 区间按来源组配对重抽 2,000 次，七类完整的 1,740 次有效。区间以当前两个种子及其选点为条件。</p>
<h2>联合 Best 与固定端点</h2><section id="matrix"></section>
<p>七类 Mask AP50-95 以百分数表示。原生稠密分支，Standard 置信度 0.001。每五轮按 Box AP 与 Mask AP 联合选点，同分取较晚。去 Tip 沿用同一选点。末六点含 Last。F50 使用局部轮次。</p>
<p>选点、阈值分析和比较共用 VAL。阶段 SupCon 只作历史参照。该结果不构成独立泛化验证。</p>
<script>
const data=DATA_JSON, $=id=>document.getElementById(id), pct=x=>(x*100).toFixed(3), pp=x=>(x>0?'+':'')+x.toFixed(3);
function table(id,header,values){
 $(id).innerHTML='<table><thead><tr>'+header.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
 values.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
table('matrix',['流程','任务','种子','轮次','Best','Last','末六点','去 Tip'],data.results.map(r=>[r.method,r.arm,r.seed,r.best_epoch,...['best','last','tail','no_tip'].map(k=>pct(r[k]))]));
table('effects',['配对差','42','142','Best 均值','95% 区间','Last','末六点','去 Tip'],data.effects.map(r=>[r.key+' '+r.contrast,pp(r.seed42),pp(r.seed142),pp(r.best),pp(r.low)+' 至 '+pp(r.high),pp(r.last),pp(r.tail),pp(r.no_tip)]));
data.effects.forEach((r,i)=>$('pair').add(new Option(r.key+' '+r.contrast,i)));
function draw(){
 const i=+$('pair').value,seed=+$('seed').value, arms=[[0,1],[2,3],[5,1],[6,1],[5,6]][i].map(n=>data.results[n*2+(seed===42?0:1)]);
 const x=e=>60+790*e/arms[0].horizon,y=a=>269-a*465;
 let v='';
 for(let n=0;n<=50;n+=10){let t=y(n/100);v+='<path stroke="#dae3e9" d="M60 '+t+'H850"/><text x="12" y="'+(t+5)+'">'+n+'%</text>'}
 for(let n=0;n<=5;n++){let e=arms[0].horizon*n/5;v+='<text x="'+x(e)+'" y="297" text-anchor="middle">E'+e+'</text>'}
 let legend=[],details=[];
 arms.forEach((a,j)=>{
  let col=j?'#a74a1c':'#00776e',rows=data.curves.filter(r=>r.arm===a.arm);
  v+='<polyline fill="none" stroke="'+col+'" stroke-width="2.4" points="'+rows.map(r=>x(r.epoch)+','+y(r.ap)).join(' ')+'"/>';
  rows.forEach(r=>v+='<circle fill="'+col+'" stroke="white" cx="'+x(r.epoch)+'" cy="'+y(r.ap)+'" r="'+(r.epoch===a.best_epoch?6:3)+'"><title>'+a.arm+' E'+r.epoch+' · '+pct(r.ap)+'%</title></circle>');
  legend.push('<b style="color:'+col+'">'+a.arm+'　'+a.method+'</b>');
  details.push(a.arm+' E'+a.best_epoch+' 为 '+pct(a.best)+'%');
 });
 $('plot').innerHTML=v;$('legend').innerHTML=legend.join('　　 ')+'　　大点为联合 Best，悬停查看每轮 AP。';
 $('details').textContent=details.join('，')+'，差值 '+pp((arms[0].best-arms[1].best)*100)+' 个百分点。';
}
$('pair').onchange=draw;$('seed').onchange=draw;draw();
</script></html>"""
    require(read(OUT/'INITIALIZATION_DECISION.json')['selected']=='COCO','J0 identities')
    raw=html.replace('DATA_JSON',json.dumps(data,ensure_ascii=False,allow_nan=False)).encode()
    target=d/'index.html'
    if not target.exists():
        save_once(target,raw)
    require(target.read_bytes()==raw,'HTML identity')


if __name__=='__main__':
    mode,=sys.argv[1:]
    require(mode in ('preview','final'),'mode')
    dest=BASE/'figure_check' if mode=='preview' else OUT/'report'
    dest.mkdir(exist_ok=True)
    data=assemble(dest,mode=='preview')
    vector(dest,data)
    interactive(dest,data)
    save(dest/'MANIFEST.json',{p.name:sha256(p) for p in sorted(dest.iterdir()) if p.name!='MANIFEST.json'})
    print(mode,len(data['results']),len(data['effects']))
