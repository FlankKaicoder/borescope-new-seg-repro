"""Standalone comparison of aggregate, pinned VAL measurements only."""
import json
from .science import DEST,rows,GROUPS,save_once,require

TEMPLATE="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Phase 7 · 七类孔探缺陷分割</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#142b40;font:15px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1120px;padding:28px 20px 50px}header{border-left:6px solid #157365;padding-left:20px}
small{color:#436176;letter-spacing:.07em}h1{font-size:clamp(23px,3vw,34px);margin:6px 0}h2{font-size:18px;margin:0 0 10px}
p{color:#456075;margin:8px 0}section,form{background:white;border-radius:12px;border:1px solid #dae4e8;padding:20px;margin-top:16px}
form{display:flex;align-items:end;gap:16px;flex-wrap:wrap}label{flex:1;min-width:168px;font-weight:bold}
select{font:inherit;font-weight:normal;display:block;width:100%;padding:8px;margin-top:6px;border:1px solid #8da2b0;border-radius:4px;background:white;color:inherit}
button{font:inherit;border:none;border-radius:6px;cursor:pointer;background:#164967;color:white;padding:9px 16px}
#take{color:#124777;font-size:17px;font-weight:bold;display:block;margin-top:16px}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:7px 12px;border-bottom:1px solid #e4edf1}
th{color:#476178;font-weight:normal}th:first-child,td:first-child{text-align:left;padding-left:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid section{min-width:0}
.pos{color:#036959}.neg{color:#ac461c}b{font-weight:600}.bar{height:10px;background:#f1f4f6;position:relative;min-width:72px;border-radius:3px}
.bar:after{content:'';position:absolute;left:50%;top:-2px;height:14px;border-left:1px solid #a4b6c1}
.bar i{position:absolute;top:0;height:10px;border-radius:2px}a{color:#125981}
@media(max-width:780px){.grid{display:block}main{padding:18px 10px}section,form{padding:13px}th,td{padding:6px}}
</style>
<main>
<header><small>PHASE 7　/　V1 VAL　·　154 图　·　296 实例　·　89 个来源代理组</small>
<h1>七类孔探缺陷实例分割</h1>
<p>两种子下，U32 纯微调的七类 Best 均值最高。加入 SupCon 后，两种子在 93 FP 内均多检出 4 个实例，末六点均下降。</p></header>
<form onsubmit="return false">
<label>对照<select id="a"></select></label><label>候选<select id="b"></select></label>
<label>统计范围<select id="seed"><option value="mean">两种子均值</option><option value="42">Seed42</option><option value="142">Seed142</option></select></label>
<button type="button" id="swap">交换</button></form>
<section><h2 id="pair"></h2><div class="wrap" id="core"></div>
<output id="take" aria-live="polite"></output><p id="note"></p></section>
<div class="grid"><section><h2>七类 Mask AP 增量</h2><div class="wrap" id="cls"></div><p>条形以零为中心，每侧 25 个百分点。Tip curl 仅 3 个实例，分属 2 组。</p></section>
<section><h2>检出与误报</h2><div class="wrap" id="op"></div><p>固定阈值 0.25。末三项允许各臂在 VAL 上使用不同阈值，仅描述操作曲线，不能当作上线阈值。误报越少越好。</p></section></div>
<section><h2>不同 IoU 阈值下的 AP</h2><div id="curves" class="wrap"></div>
<p>按每个角色的 Box 与 Mask AP50–95 之和选 Best。页面只显示 MASTER。比较不同日程、训练器或起点时，差值包含这些联合变化。均值按种子等权，表中差值先用未舍入数据相减。</p>
<p>完整数据见 <a href="MATRIX.csv">含 EMA 的实验矩阵</a> · <a href="BEST.csv">单臂结果</a> · <a href="PAIRED_MEANS.csv">双种子均值</a> · <a href="ENDPOINTS.csv">权重摘要</a></p></section></main>
<script>
const data=DATA_HERE;
const labels={A0_J0:'A0 基线',A0_J1:'A0 全程 SupCon',A0_J2:'A0 全程 SupCon + PCSS',A0_cont:'A0 纯微调',A0_stage:'A0 阶段式 SupCon',A_only:'空间预训练 A-only',AN:'空间预训练 AN',U32:'U32',U32_cont:'U32 纯微调',U32_stage:'U32 阶段式 SupCon'};
const $=id=>document.getElementById(id),sign=(x,p=3)=>(x>0?'+':'')+x.toFixed(p);
for(const s of ['a','b']) for(const [v,k] of Object.entries(labels)) $(s).add(new Option(k,v));
$('a').value='U32_cont';$('b').value='U32_stage';
function render(){
 const [a,b]=['a','b'].map(k=>data[$(k).value][$('seed').value]);
 const title=v=>v.task+(v.best_epoch?' · E'+v.best_epoch:'');
 $('pair').textContent='对照 '+title(a)+'　→　候选 '+title(b);
 function table(id,pairs,n=3,bars=false){
 let html='<table><thead><tr><th>指标</th><th>对照</th><th>候选</th><th>变化</th>'+(bars?'<th>方向</th>':'')+'</tr></thead><tbody>';
 for(const [name,k] of pairs){
 const x=a[k],y=b[k],d=y-x,w=Math.min(50,Math.abs(d)*2),color=d<0?'#c96530':'#14796a';
 html+='<tr><td>'+name+'</td><td>'+x.toFixed(n)+'</td><td>'+y.toFixed(n)+'</td><td><b>'+sign(d,n)+'</b></td>';
 if(bars)html+='<td><div class="bar"><i style="left:'+(d<0?50-w:50)+'%;width:'+w+'%;background:'+color+'"></i></div></td>';
 html+='</tr>';}
 $(id).innerHTML=html+'</tbody></table>';}
 table('core',[['Mask AP · Best','best'],['Last','last'],['末六点','tail6'],['去 Tip · Best','no_tip'],['Mask AP50','mask_ap50'],['Mask AP75','mask_ap75'],['Box AP','box_ap50_95'],['固定阈值召回率 %','recall'],['固定阈值精确率 %','precision']]);
 table('cls',['Burn','Crack','Dent','Material missing','Tears','Tip curl','Corrosion'].map(k=>[k,'mask_'+k.toLowerCase().replace(' ','_')]),2,true);
 table('op',[['TP','mask_tp'],['FP','mask_fp'],['命中来源组','all_groups'],['Burn TP','burn_tp'],['Burn FP','burn_fp'],['Corrosion TP','corrosion_tp'],['Corrosion FP','corrosion_fp'],['125 TP 时 FP','nearest_125_mask_fp'],['93 FP 内 TP','max_tp_fp_le_93_mask_tp'],['70 FP 内 TP','max_tp_fp_le_70_mask_tp']],$('seed').value==='mean'?1:0);
 table('curves',Array.from({length:10},(_,i)=>50+i*5).flatMap(n=>[['Mask AP'+n,'mask_ap'+n],['Box AP'+n,'box_ap'+n]]),2);
 $('take').textContent='候选减对照　Best '+sign(b.best-a.best)+' pp　Last '+sign(b.last-a.last)+' pp　末六点 '+sign(b.tail6-a.tail6)+' pp';
 const effects=['42','142'].map(s=>sign(data[$('b').value][s].best-data[$('a').value][s].best));
 $('note').textContent='Seed42 与 Seed142 的 Best 差值分别为 '+effects.join('、')+' pp。两次下游训练共享既定的上游初态，无法估计独立预训练方差。';}
for(const el of document.querySelectorAll('select'))el.onchange=render;
$('swap').onclick=()=>{const t=$('a').value;$('a').value=$('b').value;$('b').value=t;render()};render();
</script></html>"""


def main():
    def numeric(r):
        return {k:float(v) for k,v in r.items() if k not in ("task","method","seed42","seed142")}
    by={r["task"]:r for r in rows(DEST/"BEST.csv")}
    means={r["method"]:r for r in rows(DEST/"PAIRED_MEANS.csv")}
    data={}
    for name,tasks in GROUPS.items():
        records={str(by[t]["seed"]):dict(numeric(by[t]),task=t) for t in tasks}
        require(set(records)=={"42","142"} and [means[name][k] for k in ("seed42","seed142")]==list(tasks),
                "Invalid paired data")
        data[name]=dict(records,mean=dict(numeric(means[name]),task="/".join(tasks)))
    encoded=json.dumps(data,allow_nan=False,separators=(",",":"))
    require("<" not in encoded and ">" not in encoded,"Invalid embedded data")
    save_once(DEST/"COMPARE.html",TEMPLATE.replace("DATA_HERE",encoded).encode())
    print("PASS_VIEW",len(data))


if __name__=="__main__":
    main()
