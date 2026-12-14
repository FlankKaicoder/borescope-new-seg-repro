"""Synthetic contracts only. No runs, files written, real inputs, model calls or acceptance receipts."""
from copy import deepcopy
from hashlib import sha256
import sys
import unittest
from unittest.mock import patch

from . import fairness as f

D = f.digest
N = f.native
PIN = D("synthetic")


def fixture(seed, arm):
    """Identity-shaped values only. This fixture never passes through the formal archive reader."""
    native_id = D(["single",seed])
    master = native_id if arm == "j0" else D([seed,arm])
    projection = None if arm == "j0" else N.PROJECTION_42 if seed == 42 else D(["projection",seed])
    decoder = (N.DECODER_42 if seed == 42 else D(["decoder",seed])) if arm == "pcss" else None
    post = N.POST_NATIVE_42 if seed == 42 else D(["post",seed])
    groups = dict(weight=130+f.EXTRA[arm]//2, bn=102, bias=120+f.EXTRA[arm]//2)
    cfg = dict(objective=f.OBJECTIVE, seed=seed, decoder_seed=seed, recipe="S", test_authorized=False,
               formal_h200_authorized=True, arms_serial=f.ARMS, schedule_epochs=200, epochs_per_arm=200,
               effective_updates_per_arm=4200, batch_size=32, last_batch_size=28, batches_per_epoch=21,
               native_images_per_epoch=668, imgsz=640, val_epochs=list(range(5,201,5)), val_jobs=N.pilot.JOBS,
               primary_view="one_to_many", optimizer="AdamW",clip_global_norm=10, amp_dtype="float16",
               amp_initial_scale=1,proto_fp32=True, semantic_precision=N.p5.SEMANTIC_FP32_POLICY,
               class_weights_sha256=N.p5.CLASS_WEIGHTS_SHA256, coco_sha256=N.p5.COCO_SHA256,
               supcon=8, arms={k:dict(proto_weight=24 if k=="pcss" else 0) for k in f.ARMS},prefix=None,
               frozen_class_exposures=[int(arm=="pcss")]+[0]*5, frozen_normal_slots=int(arm=="pcss"),
               frozen_active_aux_steps=int(arm=="pcss"))
    modules = {"scripts/pcss_phase6b/"+k:PIN for k in (*N.KEY_CODE,"engine/worker.py","engine/prefetch.py",
               "distill/prefix.py","b05/probe_backbones.py")}
    modules["scripts/pcss_phase6/evaluation/replay.py"] = PIN
    for k in f.DENSE_FILES:
        key = "scripts/pcss_phase6b/"+k
        modules[key] = sha256((f.BASE/key).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    task = "T0"+str(2+f.ARMS.index(arm)+(3 if seed==142 else 0))
    p = dict(architecture=f.ARCH, schedule="H200", workers=5, task=task, arm=arm, code_commit="a"*40,
             implementation=dict(modules=modules, runtime=PIN),config=cfg,manifest=D(["manifest",seed]),
             plan="synthetic" if arm=="pcss" else None, plan_sha=PIN if arm=="pcss" else None,
             native_sha256=D(["input",seed]),recipe_sha256=PIN,environment=PIN,decision_sha256=PIN)
    model = dict(arm=arm,supcon=8,pcss=cfg["arms"][arm]["proto_weight"],proto_fp32=True,
                 semantic_precision=cfg["semantic_precision"],objective=f.OBJECTIVE,end2end=False)
    e0 = dict(epoch=0,step=0,sha256=PIN,role_state_sha256=dict(MASTER=master,EMA=master),
              policy_sha256=D(model),criterion_state_sha256=D(f.clock(0)))
    s = dict(seed=seed,recipe="S",arm=arm,coco_sha256=cfg["coco_sha256"],decoder_seed=seed,prefix=None,
             objective=f.OBJECTIVE,end2end=False, code_commit=p["code_commit"],config_sha256=D(cfg),
             proto_fp32=True,semantic_precision=cfg["semantic_precision"],e0_checkpoint=e0,
             from_fresh_coco=True, native_adamw_signature_sha256=D("j0"), adamw_signature_sha256=D(arm),
             adamw_group_parameter_tensors=groups,shared_sha256=master,initial_model_state_sha256=master,
             reference_e0_sha256=N.NATIVE_42 if seed==42 and arm=="j0" else D(["reference",seed,arm]),
             removed_keys_sha256=f.REMOVED, removed_tensors=162, initial_native_state_sha256=native_id,
             initial_native_sha256=D(["legacy",seed]), initial_projection_sha256=projection,
             initial_decoder_sha256=decoder,initial_decoder_p3_sha256=None,reference_projection_sha256=projection,
             post_seed_rng_sha256=post,post_native_cpu_rng_sha256=post, supcon_weight=0 if arm=="j0" else 8,
             pcss_weight=model["pcss"],auxiliary_state_tensors=dict(projection=0 if arm=="j0" else 4,
                                                                   decoder=4 if arm=="pcss" else 0))
    s["bindings"] = dict(objective=f.OBJECTIVE,architecture=f.ARCH,prediction_view="one_to_many",
                         execution_id=task,code_commit=p["code_commit"],source_sha256=D(p["implementation"]),
                         approval_sha256=D(p),config_sha256=D(cfg),replay_summary_sha256=p["manifest"],
                         plan_sha256=p["plan_sha"])
    done = dict(policy_sha256=D(p),actual_class_exposures=cfg["frozen_class_exposures"],
                normal_slots=int(arm=="pcss"),active=int(arm=="pcss"))
    proof = dict(task=task,arm=arm,receipt_sha256=D(["receipt",task]),archive_sha256=D(["archive",task]),
                 done_sha256=D(["done",task]),adamw_sha256=D(arm),native_adamw_sha256=D("j0"),removed_keys_sha256=f.REMOVED)
    return dict(start=s, policy=p, done=done, configuration=f.protocol(s,p,done), evaluation=PIN, report=proof,
                clock=[[PIN,PIN,[0]*6,0,None]])


def group(seed):
    rows = [fixture(seed,arm) for arm in f.ARMS]
    N.compare(rows)
    return dict(seed=seed, recipe="S", initialization="COCO",prefix_sha256=None, protocol=rows[0]["configuration"],
                evaluation=PIN,native_protocol=PIN,review=PIN,selection_protocol=PIN,
                native_e0=rows[0]["start"]["initial_native_state_sha256"],native_inputs=rows[0]["policy"]["native_sha256"],
                arms=[r["report"] for r in rows])


def example(i):
    row = N.point(i)
    scale = 2**((i-1)//2000)
    row.update(criterion=f.clock((i-1)//21),loss_weights=dict(yolo=1.,supcon=0.,pcss=0.),
               proto_cv2=dict(step=i,gradient_scale_at_backward=scale,cv2_calls=[dict(branch="A",conv_fp32=dict(
                   dtype="torch.float32",finite=True,shape=[row["images"]]))]),amp_scale=scale,gradient_diagnostic=None,
               supcon_loss=None,pcss_loss=None,class_exposures=[0]*6,eligible_class_exposures=[0]*6,
               selected_class_exposures=[0]*6,active_rois=0,selected_rois=0,normal_images=0,n_bn_unchanged=None,
               native_batch_sha256=D(i),trace_sha256=PIN,matching_sha256=None,roi_target_sha256=None,
               n_replay_sha256=None,native_loss_parts=dict.fromkeys(N.p5.NATIVE_LOSS_NAMES,1.))
    return row


class SyntheticOnly(unittest.TestCase):
    def test_clock_and_rollback(self):
        before = (N.protocol, N.gains, N.training, N.collect)
        s = fixture(42,"j0")["start"]
        with self.assertRaisesRegex(RuntimeError,"synthetic"), f.dense_context({},{}):
            for i in range(1,4201):
                self.assertEqual(N.training(example(i),i,s)[:2],[D(i),PIN])
            for change in (dict(criterion=before[1](0)),dict(criterion=dict(f.clock(0),dense_gain=1)),
                           dict(native_loss_parts={"o2o_weight":0.}),dict(amp_scale=2),dict(batch_index=4)):
                with self.assertRaises(ValueError):
                    N.training(dict(example(1),**change),1,s)
            raise RuntimeError("synthetic")
        self.assertEqual(before,(N.protocol,N.gains,N.training,N.collect))
        self.assertNotIn("torch",sys.modules)

    def test_trios(self):
        a,b = group(42),group(142)
        self.assertEqual(f.combined([a,b],{})["formal_arms"],6)
        rows = [fixture(42,k) for k in f.ARMS]
        x = rows[-1]
        groups = x["start"]["adamw_group_parameter_tensors"]
        groups["weight"] += 1
        groups["bn"] -= 1
        x["configuration"] = f.protocol(x["start"],x["policy"],x["done"])
        with self.assertRaises(ValueError):
            N.compare(rows)
        for key in ("protocol","evaluation","native_protocol","review","selection_protocol"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.combined([a,dict(b,**{key:"bad"})],{})
        for key in ("receipt_sha256","done_sha256","archive_sha256","task"):
            bad = deepcopy(b)
            bad["arms"][1][key] = a["arms"][0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.combined([a,bad],{})

    def test_head_and_arms(self):
        self.assertEqual(f.REMOVED,"db58322de125143c0a73649a15368c0d8511c38b980479d796d7c6ca01ab188f")
        for arm in f.ARMS:
            r = fixture(42,arm)
            for change in (dict(removed_tensors=161),dict(end2end=True),dict(removed_keys_sha256=PIN),
                           dict(initial_model_state_sha256=PIN),dict(post_native_cpu_rng_sha256=PIN),
                           dict(native_adamw_signature_sha256=N.ADAMW_NATIVE),dict(pcss_weight=1)):
                with self.subTest(arm=arm,change=change), self.assertRaises(ValueError):
                    f.protocol(dict(r["start"],**change),r["policy"],r["done"])

    def test_l1(self):
        r = fixture(42,"j0")
        first = [example(i) for i in range(1,22)]
        parity = dict(shared=682,removed=162,output_equal=True)
        probes = []
        for i in (1,13,21):
            row = first[i-1]
            probes.append(dict(arm="j0",source_step=i,optimizer_updates=0,ema_updates=0,criterion=f.clock(0),
                   master_before_and_after_sha256=r["start"]["shared_sha256"],active_rois=0,
                   train_identity={k:row[k] for k in ("native_batch_sha256","trace_sha256",*N.PAIRS)},
                   gradient_diagnostic=dict(amp_scale=1,loss_weights=row["loss_weights"],domains={"p3":{},"proto_cv2":{}})))
        doc = dict(initial=r["start"],status="PASS_L1_ZERO_UPDATE",objective=f.OBJECTIVE, restored=True,
                   formal_training_approved=False,optimizer_steps=0,VAL=0,TEST=0,seed=42,recipe="S",arm="j0",
                   E000=PIN,dense_parity=dict(MASTER=parity,EMA=parity),train_probes=probes,actual_TAL_anchors=[8400]*3)
        f.check_l1(doc,r,first)
        for change in (dict(optimizer_steps=1),dict(restored=False),dict(actual_TAL_anchors=[8400,8400,8401]),
                       dict(train_probes=probes[:2]),dict(initial=dict(r["start"],removed_keys_sha256=PIN))):
            with self.assertRaises(ValueError):
                f.check_l1(dict(doc,**change),r,first)

    def test_control(self):
        d = fixture(42,"j0")
        c = deepcopy(d)
        del c["policy"]["config"]["objective"]
        c["policy"]["task"] = "T01"
        c["report"]["task"] = "T01"
        c["report"]["done_sha256"] = PIN
        c["report"].update(receipt_sha256=D("control receipt"),archive_sha256=D("control archive"))
        c["start"].update(initial_model_state_sha256=N.NATIVE_42,native_adamw_signature_sha256=N.ADAMW_NATIVE,
                          adamw_group_parameter_tensors=dict(weight=163,bn=126,bias=153))
        self.assertEqual(f.phase6(d,c)["removed_state_tensors"],162)
        for key in ("native_sha256","manifest","recipe_sha256","environment"):
            bad = deepcopy(c)
            bad["policy"][key] = D(key)
            with self.assertRaises(ValueError):
                f.phase6(d,bad)

    def test_dual_loss(self):
        names = N.p5.NATIVE_LOSS_NAMES
        parts = dict.fromkeys(names,1.)
        for branch in ("o2m","o2o"):
            parts.update({f"{branch}_{k}":1. for k in (*names,"loss")})
        for i in range(1,4201):
            gains = N.gains((i-1)//21)
            parts.update(o2m_weight=gains["o2m"],o2o_weight=gains["o2o"])
            f.dual_parts(dict(native_loss_parts=parts),i)
        for change in (dict(o2m_weight=.8),dict(o2o_weight=0.),dict(o2o_loss=float("nan")),dict(box_loss=2.)):
            with self.assertRaises(ValueError):
                f.dual_parts(dict(native_loss_parts=dict(parts,**change)),4200)

    def test_historical_control_contract(self):
        c = fixture(42,"j0")
        s,p = c["start"],c["policy"]
        s["recipe"] = p["config"]["recipe"] = "A0"
        p["manifest"] = f.historical.r3.PINS_A0[42]
        profile = {k:v for k,v in p["config"].items() if k != "objective"}
        old = dict(profile_sha256=D(f.historical.r3.base_protocol(profile)),
                   phase6_control_modules_sha256=f.historical.r3.critical_modules(p),
                   initial_native_sha256=N.NATIVE_42, adamw_sha256=N.ADAMW_NATIVE,
                   environment_sha256=PIN, evaluation=PIN, runtime_sha256=PIN,
                   native_and_trace_sha256=p["native_sha256"],done_sha256=PIN)
        with patch.object(f.historical,"history",return_value=old) as history:
            self.assertEqual(f.historical_j0(c,None)["control"],"R3_A0_ORIGINAL")
            history.assert_called_once_with(None,[[PIN,PIN]])
            for change in (dict(recipe="S"),dict(prefix={"transfer_sha256":PIN}),dict(seed=142)):
                with self.assertRaises(ValueError):
                    f.historical_j0(dict(c,start=dict(s,**change)),None)
            old["native_and_trace_sha256"] = PIN
            with self.assertRaises(ValueError):
                f.historical_j0(c,None)


if __name__ == "__main__":
    unittest.main()
