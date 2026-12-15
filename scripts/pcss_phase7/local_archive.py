"""Reuse the verified P00 workflow for exact, closed Phase 7 Windows result sets."""
import argparse
import os
from pathlib import Path,PureWindowsPath,PurePosixPath
import re
from unittest.mock import patch

from scripts.pcss_phase6b.p00 import archive
from scripts.pcss_phase6b.p00.archive import require,load_bytes,save_once,encoded,digest,exists

RUN="exp18/pcss-phase7-20261215"
from .replication.slots import SLOTS as REPLICATIONS
LABEL=re.compile(r"(?:[absd][0-9]{2}[anp]?|p00|round4|logs|"+ "|".join(REPLICATIONS)+r")(?:[-_][a-z0-9]+)*",re.I)


def allowed(name):
    p=PurePosixPath(name)
    require(p.parts and not p.is_absolute() and p.as_posix()==name and LABEL.fullmatch(p.parts[0]),
            "Select a Phase 7 group")
    for part in p.parts:
        require(part not in (".","..") and not re.search(r'[\\:<>"|?*\x00-\x1f]',part)
                and not part.endswith((" ",".")) and not PureWindowsPath(part).is_reserved()
                and not archive.exclusion(part),"Protected or invalid source name")
    return name


def seal(tag,sources):
    local=Path(os.environ["P7_ARCH"])
    root=local.parent.parent
    require(root/RUN==local and LABEL.fullmatch(tag),"Windows workspace")
    dest=local/archive.BATCHES/tag
    with patch.multiple(archive,RUN=RUN,PRIVATE=LABEL,allowed=allowed):
        if not exists(dest):
            archive.plan(root,tag,sources)
        plan=load_bytes(dest/archive.INVENTORY)
        require(plan==encoded(archive.freeze(local,tag,sources)),"Closed group changed")
        receipt=archive.stage(root,tag,digest(plan))
        archive.publish(root,tag,receipt["receipt_sha256"])
        checked,invent=archive.verify(root,tag,receipt["receipt_sha256"])
        name,items=archive.rows(root,dest,invent,checked)
        require(not invent["exclusions"] and all(a==b for a,b in archive.revisions(root,name,items).values()),
                "Missing or excluded files")
        print(tag,checked["member_count"],checked["archive_bytes"],checked["sha256"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    seal(args.tag,args.sources)
