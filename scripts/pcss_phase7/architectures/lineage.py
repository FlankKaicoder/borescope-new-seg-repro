"""Torch-free identity of the interrupted B04 and its one permitted continuation."""
import re

PARENT_COMMIT="516dda5d0f228988548dd74f45873f6696965c23"
PARENT_BUNDLE="899b791d645dc7f9672ea5cb5f58015da66290195f40729f88993786ef0325e2"
PIN="746c5fc0f6de80b25859273436cc2e58178bb234c6302779c5f2bc638642e2d3"
BOUND={
    "POLICY.json":"3ad98ec59f0574f3a2a77984ed6444bbaba327f3b11ea9f128b970543f82fabf",
    "START.json":"9740a73fc8240c9428d50e14332c1c5fe7c4ab5cdcf7b27850201397e7d4b2ea",
    "epochs.jsonl":"ff3085128bda47dc4c8919a734c54ee65c2d5bba0b08154f1fc55e179b046804",
    "steps.jsonl":"2c5b7b6d26854cbfb2a11b04c157ac4b2ee3c0693f360e97c258f5daca27747d",
    "run/s02/HOLD.json":"3921965d1e607f98fe66a5408e4a4d861863dd57bcc2a959babb718d42fbdd0e"}

BASE_FIELDS=dict(parent_bundle=PARENT_BUNDLE,parent_commit=PARENT_COMMIT,journal=BOUND,
                 checkpoint=PIN,begin=3072,until=4200,version=1)


def validate(extension):
    variable={"bundle":64,"code_commit":40,"gate_sha256":64,"reference_sha256":64,"implementation_sha256":64}
    if (type(extension) is not dict or set(extension)!=set(BASE_FIELDS)|set(variable)
            or any(type(extension[k]) is not type(v) or extension[k]!=v for k,v in BASE_FIELDS.items())
            or any(type(extension[k]) is not str or not re.fullmatch("[0-9a-f]{%s}"%n,extension[k])
                   for k,n in variable.items())
            or extension["bundle"]==PARENT_BUNDLE or extension["code_commit"]==PARENT_COMMIT
            or extension["gate_sha256"]!=extension["reference_sha256"]):
        raise ValueError("B04 recovery parent, suffix, or deterministic TRAIN replay mismatch")
    return extension
