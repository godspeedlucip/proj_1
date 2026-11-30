from dataclasses import dataclass


@dataclass(frozen=True)
class PatchWindow:
    start: int
    stop: int
    rule: str
    lesion: tuple | None = None


def plan_patches(length,lesions,cfg=None):
    cfg=cfg or {}
    n=96
    if length<n:
        raise ValueError("CPR has fewer than 96 rows; no padding")
    windows={}
    def add(start,rule,lesion=None):
        start=max(0,min(length-n,int(start)))
        windows[start]=PatchWindow(start,start+n,rule,lesion)
    if cfg.get("lesion_aware",True):
        for a,b in lesions:
            if not 0<=a<b<=length:
                raise ValueError("lesion outside strip")
            a,b=round(a),round(b)
            d=b-a
            if d<=48:
                u=(a+b)//2
                add(u-72,"focal",(a,b)); add(u-24,"focal",(a,b))
            elif d<=96:
                add(b-96,"tubular",(a,b)); add(a,"tubular",(a,b))
            else:
                add(a,"diffuse",(a,b))
    # Insert ordinary half-overlap windows only to bridge uncovered stretches.
    if 0 not in windows:
        add(0,"ordinary")
    if length-n not in windows:
        add(length-n,"tail")
    starts=sorted(windows)
    for a,b in zip(starts,starts[1:]):
        while b-a>96:
            a+=48
            add(a,"ordinary")
        if b-a>48 and windows[a].rule in {"ordinary","tail"} and windows[b].rule in {"ordinary","tail"}:
            add(a+48,"ordinary")
    return [windows[a] for a in sorted(windows)]
