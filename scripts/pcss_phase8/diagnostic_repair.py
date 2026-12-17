"""Narrow pinned B01 repair. An immutable failed run and one original selection opportunity."""
from tools.exp18.common import require,sha256
from .policy import ROOT,SOURCE

ORIGINAL='bb679948677511ac26b1d1cd40bc2140169d38bd15e9e56087ab37318938cc01'
OLD='3606902b5b1982b9dd7c44b712429330fac23f6b8d3aaa3cc1deb2bac6ab8ca9'
NEW='078451c0b53952803a937bb0ee8714e5f8092ca0afe8d675ea22a9a9384d8c54'


def verify(task,d,claim):
    require(task=='B01' and d==ROOT/'jobs/B01_formal_01' and claim['source']==ORIGINAL,
            'diagnostic exception scope')
    pins={'CLAIM.json':'4eac5cc6c49e94b210785405a044c5357c6b72c03ceab17a7a1159a64c2e3f53',
          'CLOSE.json':'d24d982fa384b090b06addeaa8591ea23fbb2570ef4f9d079c6f4b1168d1cd22',
          'stderr':'42b160ef10e128ab46cbab6ea74a0a0c1c6f8301f44429ee28fff0bc74179a34',
          'j1/START.json':'49f8deeb417890c5f5914854b42a5e6bd47feb7fe2643d92f5580ff049ccd24b'}
    require(all(sha256(d/k)==v for k,v in pins.items()) and
            (d/'stderr').read_bytes().endswith(b'ValueError: isolated gradient route\n'),'failure signature')
    legacy=ROOT/'src_arm05'
    require(sha256(legacy/'SOURCE.SHA256')==ORIGINAL,'original source pin')
    exceptions={'COMMIT','scripts/pcss_phase8/supervise.py','scripts/pcss_phase8/resume.py',
                'scripts/pcss_phase8/auxiliary.py'}
    for line in (legacy/'SOURCE.SHA256').read_text().splitlines():
        pin,name=line.split('  ')
        require(sha256(legacy/name)==pin and (name in exceptions or sha256(SOURCE/name)==pin),
                'unexpected recovery change '+name)
    require(sha256(legacy/'scripts/pcss_phase8/auxiliary.py')==OLD and
            sha256(SOURCE/'scripts/pcss_phase8/auxiliary.py')==NEW,'exact observer change')
    if not (ROOT/'jobs/B01_resume_01/j1').exists() and not (d/'j1/run/recovery_01').exists():
        require(not (d/'j1/steps.jsonl').read_bytes() and not (d/'j1/epochs.jsonl').read_bytes()
                and not any((d/'j1/val').iterdir()) and not any((d/'j1/predictions').iterdir())
                and not list((d/'j1').glob('gradient_*.json')),'pre-update recovery only')
