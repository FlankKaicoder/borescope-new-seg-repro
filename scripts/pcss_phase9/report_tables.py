"""Render the numbered report's numerical tables and check their published cells against the input CSVs."""
from statistics import mean
from .policy import read,require,sha256,OUT,SOURCE
from .study_index import read_csv,PUBLIC,CONTRASTS,METHODS,SEEDS

DOC=SOURCE/'docs/pcss_phase9/FINAL_REPORT.md'


def md(header,entries):
    heads=header.split('|')
    body=['| '+' | '.join(heads)+' |','|:---|'+'---:|'*(len(heads)-1)]
    for line in entries:
        require(len(line)==len(heads),'column count '+header)
        body.append('| '+' | '.join(map(str,line))+' |')
    return '\n'.join(body)


def pct(x,n=3):
    return f'{100*float(x):.{n}f}'


def delta(x,n=3):
    return f'{float(x):+.{n}f}' if abs(float(x))>=.5*10**(-n) else '0'


def name(m):
    return '历史 J0' if m=='legacy' else m


def tables():
    inp={}
    for book in ('METRICS','TRAINING','REPLAY','SUMMARY'):
        data=read(PUBLIC/(book+'.json'))
        base=PUBLIC/'training' if book=='TRAINING' else PUBLIC
        for k,pin in data['files'].items():
            path=base/(k+'.csv')
            require(sha256(path)==pin,'table mismatch '+k)
            if k in ('means','endpoints','tiers','study_flags','source_groups','paired_changes','endpoint_classes',
                     'scale_recall','stages','training_exposure','training_resources','formal_strength','virtual_adamw'):
                inp[k]=read_csv(path)
    rows={}
    avg={(r['method'],r['role'],r['span']):r for r in inp['means']}
    def val(m,k='mask_ap50_95',span='best',role='MASTER'):
        return avg[m,role,span][k]
    def gather():
        for m in METHODS:
            yield [name(m)]+[pct(val(m,q)) for q in ('box_ap50','box_ap50_95','mask_ap50','mask_ap50_95')]+[
                pct(val(m,span=span)) for span in ('last','tail6')]+[
                pct(val(m,k)) for k in ('macro6_mask_ap50_95','weighted_mask_ap50_95')]
    rows['overview']=md('方法|Box 50|Box 50–95|Mask 50|Mask 50–95|Last|Tail6|去 Tip|实例加权',gather())
    def raw():
        x={(r['method'],int(r['seed']),r['span'],r['role']):r for r in inp['endpoints']}
        for m in METHODS:
            for s in SEEDS:
                r=x[m,s,'best','MASTER']
                ema=x[m,s,'best','EMA']
                yield [name(m),s,r['epochs']]+[pct(r[k]) for k in ('box_ap50','box_ap50_95','mask_ap50',
                      'mask_ap50_95')]+[pct(x[m,s,p,'MASTER']['mask_ap50_95']) for p in ('last','tail6')]+[
                      ema['epochs'],pct(ema['mask_ap50_95'])]
    rows['seeds']=md('方法|种子|Best 轮|Box 50|Box 50–95|Mask 50|Mask 50–95|Last|Tail6|EMA 轮|EMA Best',raw())
    rows['pr']=md('方法|Box P|Box R|Mask P|Mask R|固定 TP|FP|FN|固定 P|固定 R',
        ([name(m)]+[pct(val(m,k),2) for k in ('box_precision','box_recall','mask_precision','mask_recall')]+
         [val(m,k) for k in ('mask_tp','mask_fp','mask_fn')]+
         [pct(val(m,k),2) for k in ('fixed_mask_precision','fixed_mask_recall')] for m in METHODS))
    flags={r['key']:r for r in inp['study_flags']}
    es={r['key']:r for r in inp['tiers'] if r['role']=='EMA'}
    x={(r['key'],r['span']):r for r in inp['paired_changes'] if r['role']=='MASTER' and r['seed']=='mean'}
    def effects():
        for k,t in flags.items():
            yield [k,t['contrast'].replace('legacy','历史').replace('-','−')]+[
              delta(t[f]) for f in ('seed42_pp','seed142_pp','best_pp','last_pp','tail6_pp','macro6_pp')]+[
              '交互项' if k=='K10' else t['grade']]
    rows['effects']=md('编号|差值|42|142|均值|Last|Tail6|去 Tip|主指标等级',effects())
    rows['aux']=md('对照|Box 50–95|Mask 50|实例加权|EMA Best|EMA Last|EMA Tail6|ΔTP|ΔFP|ΔFN',
        ([k]+[delta(x[k,'best'][f]) for f in ('box_ap50_95','mask_ap50','weighted_mask_ap50_95')]+
         [delta(es[k][f]) for f in ('best_pp','last_pp','tail6_pp')]+
         [delta(flags[k][f],1) for f in ('tp_change','fp_change','fn_change')] for k in CONTRASTS))
    def source():
        selected={(r['key'],r['label'],r['span']):r for r in inp['source_groups']
                 if r['seed']=='mean' and r['domain']=='mask' and r['metric']=='AP50_95'}
        def ci(a):
            return f"[{float(a['low_pp']):.3f}, {float(a['high_pp']):.3f}]"
        for k in CONTRASTS:
            a=selected[k,'macro7','best']
            t=selected[k,'macro6_without_tip','best']
            yield [k,ci(a),pct(a['positive'],1),f"[{float(a['loo_min_pp']):.3f}, {float(a['loo_max_pp']):.3f}]",
                   a['loo_sign_changes'],ci(t),ci(selected[k,'macro7','last'])]
    rows['groups']=md('对照|Best 区间|正值占比 %|逐组剔除范围|异号数|去 Tip 区间|Last 区间',source())
    sig=read(OUT/'engineering/SAMPLING.json')
    labels=sig['class_order']
    rows['classes']=md('方法|'+'|'.join(f'{n} ({v})' for n,v in zip(labels,sig['support'],strict=True)),
       ([name(m)]+[pct(mean(float(r['mask_ap50_95']) for r in inp['endpoint_classes']
              if r['method']==m and r['span']=='best' and r['label']==c),2) for c in labels] for m in METHODS))
    scales=['size_tiny','size_small','size_medium','size_large','tiny_burn','tiny_dent','large_corrosion']
    def recall():
        for m in METHODS:
            yield [name(m)]+[pct(mean(float(r['recall']) for r in inp['scale_recall'] if r['method']==m and
                                  r['span']=='best' and r['stratum']==key),2) for key in scales]
    rows['scales']=md('方法|微小 (103)|小 (76)|中 (62)|大 (55)|微小 Burn (31)|微小 Dent (26)|大腐蚀 (19)',recall())
    def stages():
        for m in METHODS:
            values=[r for r in inp['stages'] if r['role']=='MASTER' and r['method']==m]
            yield [name(m)]+[f"{mean(float(r['mean_pct']) for r in values if int(r['from_epoch'])==e):.2f}"
                   for e in (5,55,105,155)]+[f"{float(r['sd_pp']):.3f}" for r in values if r['from_epoch']=='175']
    rows['stages']=md('方法|E005–050|E055–100|E105–150|E155–200|末六点 σ42|末六点 σ142',stages())
    def strength():
        for r in inp['formal_strength']:
            if r['domain']=='native':
                yield [r['method'],r['component'],f"{r['n']}/{r['positions']}"]+[
                  f'{float(r[k]):.3f}' for k in ('p10','median','p90','maximum','mean_cosine')]+[r['opposing']]
    rows['strength']=md('方法|分量|有效位置|P10|中位|P90|最大|平均余弦|余弦负值数',strength())
    def costs():
        native=read_csv(PUBLIC/'native.csv')
        for m in METHODS[1:]:
            r=[r for r in inp['training_resources'] if r['method']==m]
            total=sum(float(q['step_seconds']) for q in r)
            count=next(int(x['train_total']) for x in native if x['method']==m)
            yield [m,f'{count:,}']+[q['supervised_seconds'] for q in r]+[
              f'{total/2:.1f}',f"{mean(float(q['packet_seconds']) for q in r):.1f}",
              f'{267200/total:.1f}',f"{max(float(q['allocated_mib']) for q in r):.1f}",
              f"{max(float(q['reserved_mib']) for q in r):.0f}"]
    rows['costs']=md('方法|训练参数|监督秒 42|监督秒 142|更新秒|供数秒|图/更新秒|峰值分配 MiB|峰值保留 MiB',costs())
    exposure={(a['method'],int(a['seed'])):a for a in inp['training_exposure']}
    def exposure_rows():
        for label,m,k in [('S0、S1 可用区域','S0','valid'),('S0 合格锚点','S0','anchors'),
                          ('S1 合格锚点，含 A0、SP 的相同分支','S1','anchors'),
                          ('S0 同来源关系数','S0','within_source'),('S1 同来源关系数','S1','within_source'),
                          ('P0、A0、SP 各自有效 ROI','P0','roi'),('解码器活跃步','P0','decoder_steps'),
                          ('解码器无监督步','P0','neither_active')]:
            yield [label]+[f"{int(exposure[m,s][k]):,}" for s in SEEDS]
    rows['exposure']=md('项目|Seed42|Seed142',exposure_rows())
    cases=PUBLIC/'case_counts.csv'
    require(sha256(cases)==read(PUBLIC/'CASES.json')['table'],'pattern counts')
    pattern={(a['key'],a['pattern']):a['instances'] for a in read_csv(cases)}
    fields=('repeated_gain','repeated_loss','single_gain','single_loss','opposite','both_miss')
    rows['cases']=md('对照|两种子均新增命中|两种子均丢失|仅一种子新增|仅一种子丢失|两种子相反|两方法两种子都漏',
                     ([k]+[pattern[k,a] for a in fields] for k in ('K3','K4','K7','K9')))
    def selection():
        reason={'A0':'均值优先，重点查看 Crack 与腐蚀之间的取舍','J0':'控制复核工作量，作为工程参照',
                'SP':'侧重漏检，允许承担更多误报并复核种子差异'}
        scores=read(PUBLIC/'METRICS.json')
        for m in sorted(scores['candidates'],key=lambda x:-float(val(x))):
            epochs=[a['epochs'] for a in inp['endpoints'] if a['method']==m and a['role']=='MASTER'
                    and a['span']=='best']
            yield [m,' / '.join(epochs),pct(val(m)),pct(val(m,span='tail6')),val(m,'mask_fn'),
                   val(m,'mask_fp'),reason[m]]
    rows['selection']=md('候选|42 / 142 轮次|Best %|Tail6 %|FN|FP|适合优先核查的场景',selection())
    return rows


def verify():
    doc=DOC.read_text(encoding='utf8')
    for name,body in tables().items():
        require(doc.count(f'<!-- {name} -->\n'+body)==1,'report cells '+name)
    print('Verified report tables',len(tables()))


if __name__=='__main__':
    verify()
