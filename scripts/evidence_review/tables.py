"""Readable appendix from de-identified CSV tables; Python standard library only."""
from pathlib import Path
import csv
from statistics import mean
from collections import defaultdict
root=Path(__file__).resolve().parents[2]
dest=root/'docs/evidence_review'
def read(k):
    with (root/'results/evidence_review'/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def n(v,d=3,sign=False):
    if v is None or v=='':return '—'
    return format(float(v),('+' if sign else '')+'.'+str(d)+'f')
def table(head,data):
    h=head.split()
    out=['| '+' | '.join(h)+' |','|:--|'+'--:|'*(len(h)-1)]
    for v in data:
        assert len(v)==len(h)
        out.append('| '+' | '.join(str(x) for x in v)+' |')
    return '\n'.join(out)
def history():
    rows=read('history_matrix')
    parts=['''# 下游证据台账

[返回报告](REPORT.md) · [逐臂参数和全部数值](../../results/evidence_review/history_matrix.csv) · [分端点表](../../results/evidence_review/history_endpoints.csv) · [汇总对照](../../results/evidence_review/history_contrasts.csv)

B、M 表示框和掩码，50 表示 IoU 0.50，不带 50 的 AP 是 50–95。单位为 %。六类去掉 Tip curl，权重按 VAL 实例数。TP/FP/FN 是同轮 Mask 固定工作点，P/R 是原生 Standard 掩码指标。斜线不表示比值。列“原读数”采用该段历史主口径或原有诊断终点，不表示全部是预注册成功标准。时钟为该段本地轮次，第一列代码由阶段号和历史任务号组成。横向对比请先查报告中的可比性说明。

Exp15–16 对应 E100，Exp18 与 P1–4 对应 E200，P5–9 取已冻结的联合 Best。Exp18 AP50 来自三位有效数字的历史控制台，P1 是 Pilot 与机制诊断。P1 的 AN 在精度修复窗口保留末轮与末六点，此处不补选全程 Best。其余空项表示没有同口径数据。''']
    blocks=[['E15','E16'],['E18','P1'],['P2','P3','P4'],['P5','P6'],['P7'],['P8'],['P9']]
    for phases in blocks:
        x=sorted([r for r in rows if r['phase'] in phases],key=lambda r:(r['uid'],int(r['seed'])))
        parts.append('## '+'、'.join(phases)+' · '+str(len(x))+' 条')
        def row(r):
            met=['box_ap50','box_ap50_95','mask_ap50','mask_ap50_95','noTip_mask_ap50_95','weighted_mask_ap50_95']
            return [r['uid'],r['seed'],'E'+str(int(float(r['epoch']))),*[n(r[k]) for k in met],
                    '/'.join(n(r['mask_'+k],2) for k in ['precision','recall']),
                    '/'.join(n(r['mask_'+k],0) for k in ['tp','fp','fn'])]
        parts.append(table('实验 Seed 原读数 B50 B-AP M50 M-AP 六类 实例加权 P/R TP/FP/FN',[row(r) for r in x]))
        def row2(r):
            return [r['uid'],r['seed'],r['recipe'],r['init'],r['region']+' ×'+n(r['region_weight'],3) if r['region']!='none' else '—',
                    r['spatial_or_other']+' ×'+r['aux_weight'] if r['spatial_or_other']!='none' else '—',
                    n(r['best_epoch'],0),*[n(r[k+'_mask_ap50_95']) for k in ['best','last','tail6']]]
        parts.append(table('实验 Seed 配方 初态 区域项 空间或其他项 Best轮 Best Last 末六点',[row2(r) for r in x]))
    parts.append('## 原口径下的增量')
    parts.append('以下仅汇总两臂历史主口径相同的比较，按同种子相减后等权平均。跨配方桥接和替代端点详见 CSV。配方、结构或预训练成包变化时，只能解释整包效应。')
    by=defaultdict(list)
    for q in read('history_contrasts'):
        if q['original_both']=='True':by[q['pair']].append(q)
    output=[]
    for k,rs in by.items():
        def val(j):
            x=[float(r[j]) for r in rs if r[j]!='']
            return n(mean(x),3,True) if len(x)==len(rs) else '—'
        output.append([k,*[next((n(q['mask_ap50_95'],3,True) for q in rs if q['seed']==s),'—') for s in ('42','142','242')],
                       *[val(j) for j in ['mask_ap50_95','box_ap50_95','noTip_mask_ap50_95','weighted_mask_ap50_95','mask_tp','mask_fp']]])
    parts.append(table('比较 M42 M142 M242 M均差 B均差 M六类 M加权 ΔTP ΔFP',output))
    return '\n\n'.join(parts)
def instances():
    parts=['''# 同一实例和来源组的配对证据

[返回报告](REPORT.md) · [来源组分位区间](../../results/evidence_review/paired_ap.csv) · [逐实例配对汇总](../../results/evidence_review/instance_pairs.csv) · [工作点](../../results/evidence_review/equal_budget.csv)

所有表均取历史各自联合 Best。B 与 M 的差值单位为 pp。区间利用原有来源代理组重抽矩阵。删一组反向只统计严格反号。新增、丢失和 FP 是两种子均值，因而可能含半个实例。共同 Mask 命中先按 seed 和 GT 取交集，再汇总两种子的配对观测数。IoU、分数、外溢和漏涂是共同命中的配对均差，量纲为比例。三类面积量使用同一预测和 GT 掩码，外溢与漏涂均除以 GT 面积。''']
    def index(data,keys):return {tuple(r[k] for k in keys.split()):r for r in read(data) if r['span']=='Best'}
    p=index('paired_ap','pair domain label metric')
    g=index('geometry_recall','pair domain stratum')
    e=index('error_changes','pair domain label type')
    i=index('instance_pairs','pair matched_on stratum metric')
    labels=['ALL','Burn','Crack','Dent','Material missing','Tears','Tip curl','corrosion']
    for pair in dict.fromkeys(k[0] for k in p):
        parts.append('## '+pair)
        a=[];b=[];c=[]
        for l in labels:
            def ap(d='mask',m='AP'):return p[pair,d,l,m]
            def val(m):return n(ap('mask',m)['value'])
            z=ap()
            a.append([l,n(ap('box')['value']),val('AP50'),val('AP75'),val('AP'),n(z['s42']),n(z['s142']),
                      '['+n(z['lo'],2)+', '+n(z['hi'],2)+']',z['valid'],z['loo_reverse']])
            q=g[pair,'mask',l];w=e[pair,'mask',l,'FP']
            b.append([l,q['n'],q['groups'],*[n(q[k],1) for k in ['hit_ref','hit_new','gained','lost']],
                      *[n(w[k],1) for k in ['value','wrong_class','partial','duplicate','background','other_partial']]])
            s=i.get((pair,'mask',l,'iou'),{})
            def diff(k):return n(i.get((pair,'mask',l,k),{}).get('value'),4,True)
            c.append([l,s.get('observations','0'),*[diff(k) for k in ('loc','seg','conf','area_ratio','extra','missing','best')]])
        parts.append(table('类别 B-AP M50 M75 M-AP M42 M142 M区间 有效重抽 删组反号',a))
        parts.append(table('类别 GT 组 参照TP 新TP 新增 丢失 ΔFP 错类 同类偏位 重复 背景 异类偏位',b))
        parts.append(table('类别 共同数 框IoU 掩码IoU 分数 面积比 外溢 漏涂 全GT最优IoU',c))
    return '\n\n'.join(parts)
if __name__=='__main__':
    for filename,content in [('HISTORY',history()),('PAIRS',instances())]:
        (dest/(filename+'.md')).write_text(content+'\n',encoding='utf8',newline='\n')
