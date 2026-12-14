"""Reproduce the public B04 figure from anonymous aggregates, with no private inputs."""
import csv
from pathlib import Path
from xml.etree.ElementTree import fromstring

OUT = Path(__file__).resolve().parents[3] / "results/pcss_phase6b/b04"


def table(path):
    with (OUT / path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def render():
    rows = {r["mode"]: r for r in table("cross_seed.csv") if r["label"] == "all"}
    tiny = {(r["schedule"], seed): int(r["selected"]) for seed in (42, 142)
            for r in table(f"a0_seed{seed}/by_class_scale.csv") if r["label"] == "Burn" and r["size"] == "tiny"}
    columns = (("未共同覆盖的配对", "521 个配对中", 30),
               ("未共同覆盖的组", "327 个来源组中", 15),
               ("极小 Burn 曝光", "Seed 42 · 次", 80),
               ("极小 Burn 曝光", "Seed 142 · 次", 80))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 250" role="img">',
           '<title>严格重排与全局重排的共同覆盖相同，后者进一步增加极小 Burn 监督次数。</title>',
           '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;fill:#132f43;'
           'font-size:16px}.head{font-weight:bold}.sub{fill:#475e6d;font-size:14px}</style>',
           '<rect width="960" height="250" rx="10" fill="#f5f8fa"/>',
           '<text x="24" y="34" class="head">A0 · 双种子</text>',
           '<text x="24" y="57" class="sub">200 轮离线回放</text>']
    for j, (name, caption, _) in enumerate(columns):
        x = 146 + j * 204
        out += [f'<text x="{x}" y="34" class="head">{name}</text>',
                f'<text x="{x}" y="57" class="sub">{caption}</text>']
    for i, (mode, label, color) in enumerate((("historical", "历史匹配", "#526f88"),
                                             ("strict", "逐步严格", "#077c72"),
                                             ("global_once", "一次全局", "#b66d27"))):
        y = 82 + i * 45
        r = rows[mode]
        values = [521-int(r["common_instances"]), 327-int(r["common_groups"]), tiny[mode,42], tiny[mode,142]]
        out.append(f'<text x="24" y="{y+16}" class="head">{label}</text>')
        for j, value in enumerate(values):
            x = 146 + j * 204
            length = 145 * value / columns[j][2]
            out += [f'<rect x="{x}" y="{y}" width="145" height="20" fill="#e2eaf0"/>',
                    f'<rect x="{x}" y="{y}" width="{length:.2f}" height="20" fill="{color}"/>',
                    f'<text x="{x+152}" y="{y+16}" class="head">{value}</text>']
    out += ['<text x="24" y="228" class="sub">各列独立零基线。前两列为未同时进入两个种子曝光的数量。'
            '后两列所增的独立配对均来自同一张图。</text>', '</svg>']
    raw = ("\n".join(out)+"\n").encode()
    fromstring(raw)
    return raw


if __name__ == "__main__":
    dest = OUT / "coverage.svg"
    content = render()
    if dest.exists():
        if dest.read_bytes() != content:
            raise RuntimeError("Figure differs from public release")
    else:
        with dest.open("xb") as stream:
            stream.write(content)
