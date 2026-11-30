import numpy as np
from .geometry import arc


def augment_centerline(record,rng):
    points=record["centerline"] if isinstance(record,dict) else record
    controls=arc(points,n=4)[1]
    moves=np.asarray([[5,0],[-5,0],[0,5],[0,-5]])[rng.integers(0,4,4)]
    return controls+moves,moves
