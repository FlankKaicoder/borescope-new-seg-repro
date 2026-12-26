"""Create a new portable, de-identified review folder + ZIP from a clean branch."""
from verify import verify,root,dest,require
import re,base64,os,hashlib,zipfile,subprocess,sys
from pathlib import Path
from html import escape
order=['REPORT','DESIGN','HISTORY','PAIRS','README','GPT_REVIEW']
title=['研究报告','候选设计','77 条轨迹','同实例对照','统计口径','审查提纲']
def inline(s):
    x=escape(s)
    x=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',x)
    def link(m):
        k=m[2]
        target='#'+k[:-3] if k.endswith('.md') else k.removeprefix('../../')
        return f'<a href="{target}">{m[1]}</a>'
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',link,x)
def article(name):
    lines=(dest/(name+'.md')).read_text(encoding='utf8').splitlines()
    s=[];i=0
    math=['f(w) = Σⱼ wⱼ Fⱼ / (Σⱼ wⱼ + ε)    ·    zᵢ = norm(h((1−αᵢ) f(pᵢ) + αᵢ f(cᵢ)))',
          'Xᵢ = Rᵢ(F_A) − qᵢ sg(Rᵢ(F_N))    ·    L局部 = Σᵢ aᵢ wᵧᵢ [CE(D(Xᵢ), Yᵢ) + DiceLoss(D(Xᵢ), Yᵢ)] / max(1, Σᵢ aᵢ)',
          'bⱼ = exp(−dⱼ / τ)    ·    L边界 = Σⱼ∈V bⱼ |pⱼ−yⱼ| / (Σⱼ∈V bⱼ + ε)']
    while i<len(lines):
        x=lines[i];i+=1
        if not x:continue
        if x.startswith('~~~'):
            a=[]
            while lines[i]!='~~~':a.append(lines[i]);i+=1
            s.append('<pre>'+escape('\n'.join(a))+'</pre>');i+=1
        elif x.startswith('$$'):
            while lines[i]!='$$':i+=1
            s.append('<p class="math">'+math.pop(0)+'</p>');i+=1
        elif x.startswith('#'):
            n=len(x)-len(x.lstrip('#'))
            s.append(f'<h{n} id="{name}{i}">'+inline(x[n:].strip())+f'</h{n}>')
        elif x.startswith('!['):
            alt,p=re.match(r'!\[(.*)\]\((.*)\)',x).groups()
            png=(dest/p).read_bytes()
            s.append('<img alt="'+escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(png).decode()+'">')
        elif x.startswith('|'):
            def row(y,cell):return '<tr>'+''.join(f'<{cell}>'+inline(t.strip())+f'</{cell}>' for t in y.strip('|').split('|'))+'</tr>'
            s.append('<div class="scroller"><table><thead>'+row(x,'th')+'</thead><tbody>');i+=1
            while i<len(lines) and lines[i].startswith('|'):s.append(row(lines[i],'td'));i+=1
            s.append('</tbody></table></div>')
        elif x.startswith('- '):s.append('<p class="li">•　'+inline(x[2:])+'</p>')
        else:s.append('<p>'+inline(x)+'</p>')
    return '<article id="'+name+'">'+'\n'.join(s)+'</article>'
def html():
    css="""*{box-sizing:border-box}html{scroll-padding-top:82px}body{margin:0;background:#f6f8fa;color:#152e41;font:16px/1.85 "Microsoft YaHei","PingFang SC",sans-serif}
    main,nav{max-width:1160px;margin:auto}header{background:#132f45;position:sticky;top:0;z-index:10}
    nav{padding:15px 20px;display:flex;gap:26px;overflow:auto;white-space:nowrap}nav a{color:#fff;font-weight:bold}
    article{background:white;padding:clamp(14px,4vw,48px);margin-bottom:28px}a{color:#006b68;text-decoration:none}a:hover{text-decoration:underline}
    h1{font-size:clamp(24px,3.3vw,37px);margin:0 0 24px;line-height:1.42}h2{font-size:24px;margin-top:42px;border-top:2px solid #187979;padding-top:20px}
    h3{font-size:19px;margin:30px 0 10px;color:#036866}strong{font-weight:bold;color:#0a5e5e}
    p{margin:.85em 0;overflow-wrap:anywhere}.li{padding-left:20px;text-indent:-20px}
    .scroller{overflow:auto;margin:20px 0 28px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.6}
    th{background:#e0eeef;color:#0c4146}td,th{text-align:right;border-bottom:1px solid #e0e6ec;white-space:nowrap;padding:9px 11px}
    td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f6f9fb}td:last-child,td:nth-child(2){white-space:normal;min-width:5em}
    tr:hover{background:#ebf6f5}img{display:block;max-width:100%;margin:25px auto}
    pre,.math{background:#edf4f5;padding:16px;overflow:auto}pre{font-size:13px}
    @media print{header{display:none}body{font-size:11pt}article{padding:0;break-before:page}img,tr{break-inside:avoid}th,td{white-space:normal;font-size:8pt;padding:3px}.scroller{overflow:visible}}"""
    menu=''.join(f'<a href="#{k}">{l}</a>' for k,l in zip(order,title))
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>孔探缺陷分割 · 研究方向重审</title><style>'+css+'</style><body><header><nav>'+menu+'</nav></header><main>'+''.join(article(k) for k in order)+'</main></body></html>'
def git(*args):
    return subprocess.check_output(['git',*args],cwd=root).decode('utf8').strip()
def main():
    verify()
    require(git('branch','--show-current')=='codex/borescope-offline-evidence-review','branch')
    require(not git('status','--porcelain'),'worktree')
    head=git('rev-parse','HEAD')
    label='EvidenceReview-'+head[:10]
    folder=Path(os.environ['REVIEW']).resolve(strict=True)/label
    staged=[]
    zfile=folder.with_suffix('.zip')
    def write(k,b):
        p=folder/k
        require(not p.exists() and p.resolve().is_relative_to(folder),'fresh destination')
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(b if isinstance(b,bytes) else b.encode('utf8'))
    entries=git('ls-files','scripts/evidence_review','results/evidence_review','docs/evidence_review').splitlines()
    for k in entries:
        src=root/k
        if src.name=='.gitattributes':continue
        require(src.suffix in ('.csv','.py','.png','.md') and not src.is_symlink(),k)
        data=src.read_bytes()
        if src.suffix!='.png':
            require(not re.search(r'(?i)(?:[a-z]:[/\\](?:users|autodlwenjian)|/[r]oot/|ssh-rsa [a-z0-9+/]{50}|github_pat_[a-z0-9_]{20}|ghp_\w{30}|-----BEGIN (?:RSA )?PRIVATE KEY-----)',data.decode('utf8')),k)
        staged.append((k,data))
    folder.mkdir(exist_ok=False)
    for k,data in staged:write(k,data)
    write('READ.html',html())
    write('START.md','# 七类缺陷分割离线审查\n\n浏览器打开 [READ.html](READ.html) 即可查看六份中文文档与五张图。Markdown 入口为 [主报告](docs/evidence_review/REPORT.md) 和 [独立审查提纲](docs/evidence_review/GPT_REVIEW.md)。复核命令在 [数据说明](docs/evidence_review/README.md)。\n\n分析版本 '+head+'\n')
    def digest(x):return hashlib.sha256(x).hexdigest()
    def paths():return sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file())
    write('SHA256SUMS',''.join(digest((folder/k).read_bytes())+'  '+k+'\n' for k in paths()))
    subprocess.run([sys.executable,'-B','scripts/evidence_review/verify.py'],check=True,cwd=folder)
    with zipfile.ZipFile(zfile,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for k in paths():z.write(folder/k,k)
    with zipfile.ZipFile(zfile) as z:
        require(z.testzip() is None and z.namelist()==paths(),'member list')
        for k in paths():require(z.read(k)==(folder/k).read_bytes(),k)
    value=digest(zfile.read_bytes())
    with zfile.with_suffix('.zip.sha256').open('x',encoding='utf8',newline='\n') as f:f.write(value+'  '+zfile.name+'\n')
    print(label,len(paths()),zfile.stat().st_size,value)
if __name__=='__main__':main()
