"""Small batches are separate commands, never scheduled by the previous stage."""
from itertools import product

from .study import FIVE, THREE, PAIR, FOCUS

CONFIRM_SEEDS=tuple(range(701,711))
CONFIRM_NAMES=("product_sine","sine","half_inc","half_turn","transfer")
CONFIRM_METHODS=("base","estimated","screen_fixed")


def arms():
    opts=dict(replay={"four":True},fixed={"mode":"true_only"},
              fixed_correct={"mode":"true_only","block":"correct"},
              fixed_wrong={"mode":"true_only","block":"wrong"},
              mc1={"stream":1},mc2={"stream":2},long={"epochs":8000},
              matched_moment={"perturb":"moment"},
              in_shift={"perturb":"input","shift":.5},
              hid_shift={"perturb":"hidden","shift":.5},reorder={"order":1337},
              clip10={"clip":10.}, permuted={"layout":"blocks","shuffle":49732})
    for i in (1,2,3):
        opts[f"jitter{i}"]=dict(perturb="jitter",direction=i,magnitude=.1)
        opts[f"restart{i}"]=dict(restart=i)
    for label,ratio in (("small",.5),("large",2.)):
        opts["jitter_"+label]=dict(perturb="jitter",direction=1,magnitude=.1*ratio)
        opts["sd_"+label]=dict(perturb="scale",factor=ratio)
    for name in ("random_block","wrong","correct","estimated","estimated_wrong","screen_random","partial","matched"):
        opts[name]=dict(block=name)
    for name in ("partial","matched"):
        opts["fixed_"+name]=dict(block=name,mode="true_only")
    opts["guided"]=dict(block="estimated",candidate_shift=2.)
    opts["screen_fixed"]=dict(block="estimated",mode="all_on",hard_screen=True)
    for name in ("global","layer","blocks","input","group"):
        opts[name]=dict(layout=name)
    for a in (.5,3,9,19):
        opts["z"+str(a)]=dict(a=a)
        opts["tau"+str(a)]=dict(a=a,coord="tau")
    for k in (2,4,12):
        opts["k"+str(k)]=dict(a=.75*k,b=.25*k,coord="tau")
    opts["layer_estimated"]=dict(layout="layer",block="estimated")
    opts["layer3"]=dict(layout="layer",a=3)
    opts["layer19"]=dict(layout="layer",a=19)
    opts["tanh"]=dict(activation="tanh")
    opts["wide"]=dict(width=40)
    for label in ("wide","tanh"):
        opts["fixed_"+label]=dict(opts["fixed_correct"],**opts[label])
    for label in CONFIRM_METHODS:
        opts["perm_"+label]=dict(opts.get(label,{}),permutation=144107)
    return opts


STARTS=("jitter1","jitter2","jitter3","restart1","restart2","restart3")
CORE=("mc1","mc2",*STARTS,"jitter_small","jitter_large","sd_small","sd_large","matched_moment")
BLOCK=("random_block","wrong","estimated","estimated_wrong","screen_random")
LAYOUTS=("global","layer","blocks","input","group")


def jobs(stage):
    if stage=="B1":
        return list(product(("sine",),FIVE,("replay","fixed")))
    if stage=="B2":
        return list(product(("sine",),THREE,CORE))
    if stage=="geometry":
        return list(product(("sine",),THREE,("in_shift","hid_shift","reorder","clip10")))
    if stage=="restarts":
        return list(product(("sine",),FIVE,(*STARTS,"long")))
    if stage=="B3":
        return list(product(("sine",),FIVE,("fixed_correct","fixed_wrong",*BLOCK)))
    if stage=="Bcheck":
        return list(product(PAIR[1:]+("half_turn",),THREE,("estimated","wrong","jitter1","mc1")))
    if stage=="Bextra":
        return list(product(("sine",),FIVE,("fixed_matched","fixed_partial","guided")))
    if stage=="C1":
        return list(product(PAIR,THREE,(*LAYOUTS,"permuted")))
    if stage=="C2":
        return list(product(PAIR,THREE,("z0.5","z3","z19","tau3")))
    if stage=="C9":
        return list(product(PAIR,THREE,("z9",)))
    if stage=="concentration":
        return list(product(PAIR,THREE,("k2","k12")))
    if stage=="Cextend":
        return list(product(PAIR,FIVE,("layer","group","z3","tau3","z19",
                                        "layer_estimated","layer3")))
    if stage=="D":
        return (list(product(PAIR,THREE,("base","tanh","wide")))
                +list(product(("sine",),THREE,("fixed_correct","fixed_tanh","fixed_wide"))))
    if stage=="confirm":
        return list(product(CONFIRM_NAMES,CONFIRM_SEEDS,CONFIRM_METHODS))
    if stage=="position":
        return list(product(("sine",),CONFIRM_SEEDS[:3],["perm_"+m for m in CONFIRM_METHODS]))
    raise ValueError(stage)
