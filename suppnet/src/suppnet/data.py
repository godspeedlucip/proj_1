import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from .augment import augment_centerline
from .centerline import trace_centerline
from .geometry import build_cpr
from .labels import make_labels
from .landmarks import build_ll_targets
from .patches import plan_patches


@dataclass(frozen=True)
class Resize:
    original: tuple
    shape: tuple

    def forward(self,xy):
        return (np.asarray(xy)+.5)*(np.asarray(self.shape[::-1])/self.original[::-1])-.5

    def inverse(self,xy):
        return (np.asarray(xy)+.5)*(np.asarray(self.original[::-1])/self.shape[::-1])-.5

    def image(self,image):
        y,x=np.indices(self.shape)
        p=self.inverse(np.stack((x,y),-1))
        return map_coordinates(image,[p[...,1],p[...,0]],order=1,mode="nearest")


def read_image(path):
    if isinstance(path,np.ndarray):
        return path.astype(np.float32,copy=False)
    with Image.open(path) as im:
        a=np.asarray(im.convert("L"),np.float32)
    return a/255.


def validate_groups(records):
    cases,vessels,frames={},{},set()
    for r in records:
        stage=r["stage"]; split=r["split"]; case=r["case_id"]
        if stage not in {"ll","ss"} or split not in {"train","val","test"} or not r["label_source"]:
            raise ValueError("invalid stage, split or unknown labels")
        if cases.setdefault(case,stage)!=stage:
            raise ValueError("case appears in both LL and SS cohorts")
        key=(case,r["sequence_id"],r["vessel_id"])
        if vessels.setdefault(key,split)!=split:
            raise ValueError("vessel or derivative crosses split")
        frame=(*key,r["frame_id"])
        if frame in frames:
            raise ValueError("duplicate frame and vessel")
        frames.add(frame)
        spacing=r.get("spacing_mm_xy")
        if spacing is not None and (len(spacing)!=2 or not np.isfinite(spacing).all() or min(spacing)<=0):
            raise ValueError("invalid spacing_mm_xy")


def load_manifest(path):
    path=Path(path)
    records=json.loads(path.read_text(encoding="utf-8"))
    for r in records:
        r["image"]=str(path.parent/r["image"])
    validate_groups(records)
    return records


def make_records(seed,groups):
    if groups<2:
        raise ValueError("need at least two independent groups")
    rng=np.random.default_rng(seed)
    out=[]
    h,w=176,140
    yy,xx=np.mgrid[:h,:w]
    y=np.arange(12,163,dtype=float)
    for stage in ("ll","ss"):
        for i in range(groups):
            a,b=rng.uniform(-2,2),rng.uniform(.8,1.2)
            curve=(i%3)*2.7
            def mid(v):
                return 68+a+curve*np.sin(v/39)
            def half(v):
                return 7.5+b + .5*np.cos(v/23) - (2.3*np.exp(-((v-85)/14)**2) if i%2 else 0.)
            # Render visible proximal/distal ends so the LL task is identifiable
            # from the image, not just the synthetic generator's fixed coordinates.
            excess=np.maximum(0,np.maximum(y[0]-yy,yy-y[-1]))
            tube=np.exp(-((xx-mid(yy))/half(yy))**4-(excess/3.)**2)
            branch=.21*np.exp(-((xx-95+(yy-82)*.12)/4)**2) if i%2 else 0
            image=np.clip(.12+.76*tube+branch+rng.normal(0,.017,(h,w)),0,1).astype("float32")
            c=np.c_[mid(y),y]
            left=np.c_[mid(y)+half(y)+.25,y]; right=np.c_[mid(y)-half(y)-.45,y]
            out.append(dict(image=image,case_id=f"{stage}-{i:02d}",sequence_id="0",vessel_id="0",
                            frame_id="0",stage=stage,split="train" if i<max(1,int(.8*groups)) else "test",
                            main=c[[0,-1]],lesions=c[[62,86]] if i%2 else [],centerline=c,left_xy=left,right_xy=right,
                            spacing_mm_xy=None,label_source="synthetic parametrized floating boundaries v2",seed=seed,
                            prompt_source="oracle"))
    validate_groups(out)
    return out


def prepared_ll(record,cfg):
    image=read_image(record["image"])
    t=Resize(image.shape,tuple(cfg.get("ll_shape",[256,256])))
    hm,w=build_ll_targets([record["main"],record.get("lesions",[])],t,t.shape,cfg.get("sigma",5))
    return t.image(image)[None],hm,w,t


def order_controls(main,lesions):
    main=np.asarray(main,float)
    lesions=np.asarray(lesions,float).reshape(-1,2)
    if main.shape!=(2,2):
        raise ValueError("need exactly two ordered main control points")
    if len(lesions):
        lesions=lesions[np.argsort(np.linalg.norm(lesions-main[0],axis=1),kind="stable")]
    return np.vstack([main[0],lesions,main[1]]),lesions


def crop_context(image,main,lesions,cfg,override=None):
    controls,lesions=order_controls(main,lesions)
    path=trace_centerline(image,controls if override is None else override,cfg)
    strip=build_cpr(path,cfg)
    # An odd number of intermediate controls can guide FMM but not lesion windows.
    intervals=[]
    if len(lesions) and not len(lesions)%2:
        rows=strip.project(lesions)[:,0]
        intervals=[(min(a,b),max(a,b)) for a,b in zip(rows[::2],rows[1::2]) if abs(a-b)>.5]
    return strip,plan_patches(len(strip.xy),intervals,cfg)


def project_labels(record,strip,image_shape):
    rows=np.arange(len(strip.xy))
    contours=[]
    for k in ("left_xy","right_xy"):
        proj=strip.project(record[k])
        order=np.argsort(proj[:,0],kind="stable")
        pos,index=np.unique(proj[order,0],return_index=True)
        # Nearest endpoint for sub-row differences caused by the reprojection;
        # larger unsupported margins are marked invalid.
        v=np.interp(rows,pos,proj[order[index],1])
        v[(rows<pos[0]-2)|(rows>pos[-1]+2)]=np.nan
        contours.append(v)
    coords=np.sort(np.stack(contours,1),axis=1) if record.get("unordered_proxy_boundary") else np.stack(contours,1)
    mask=strip.valid(image_shape)
    idx=np.clip(np.floor(np.nan_to_num(coords,nan=-1)+.5).astype(int),0,62)
    valid=((coords>=0)&(coords<=62)).all(1)&mask[np.arange(len(mask)),idx[:,0]]&mask[np.arange(len(mask)),idx[:,1]]
    return coords,valid


def prepared_ss(record,cfg,rng=None):
    image=read_image(record["image"])
    strip,windows=crop_context(image,record["main"],record.get("lesions",[]),cfg)
    moves=None
    if rng is not None:
        cols,valid=project_labels(record,strip,image.shape)
        if valid.sum()<2:
            raise ValueError("not enough valid source boundaries for augmentation")
        r=np.flatnonzero(valid)
        record=dict(record,left_xy=strip.to_image(r,cols[r,0]),right_xy=strip.to_image(r,cols[r,1]))
        controls,moves=augment_centerline(strip.center,rng)
        controls=np.clip(controls,[0,0],[image.shape[1]-1,image.shape[0]-1])
        strip,windows=crop_context(image,record["main"],record.get("lesions",[]),cfg,controls)
    strip_image=strip.sample(image)
    coords,valid=project_labels(record,strip,image.shape)
    if not valid.any():
        raise ValueError("no valid boundary rows")
    samples=[]
    for p in windows:
        sl=slice(p.start,p.stop)
        samples.append((strip_image[sl][None],make_labels(coords[sl],cfg.get("radius",2),valid=valid[sl])))
    return strip,windows,samples,coords,valid,moves


def polygon_mask(shape,polygons):
    h,w=shape
    m=Image.new("1",(w,h))
    d=ImageDraw.Draw(m)
    for polygon in polygons:
        if len(polygon)>=6:
            d.polygon(list(map(tuple,np.reshape(polygon,(-1,2)))),fill=1)
    return np.array(m,dtype=bool,copy=True)


def arcade_manifest(root,output,limit=20):
    """Derive longest unbranched skeleton paths from COCO SYNTAX objects.

    The original pixel polygon is not an independent subpixel clinical annotation.
    Dataset groups here are images; no patient grouping is supplied.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.ndimage import map_coordinates
    from skimage.morphology import thin
    root,output=Path(root),Path(output)
    out=[]
    for split in ("train","test"):
        folder=root/split
        files=sorted((folder/"annotations").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no COCO annotations at {folder}")
        coco=json.loads(files[0].read_text(encoding="utf-8"))
        images={r["id"]:r for r in coco["images"]}
        processed=0
        for row in coco["annotations"]:
            if processed>=limit:
                break
            if row.get("iscrowd",0) or not isinstance(row["segmentation"],list):
                continue
            ir=images[row["image_id"]]
            shape=(ir["height"],ir["width"])
            m=polygon_mask(shape,row["segmentation"])
            yx=np.argwhere(thin(m))
            if len(yx)<100:
                continue
            ix={tuple(p):i for i,p in enumerate(yx)}
            edges=[(i,ix[(y+dy,x+dx)],float(np.hypot(dx,dy))) for i,(y,x) in enumerate(yx)
                   for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)) if (y+dy,x+dx) in ix]
            if not edges:
                continue
            i,j,v=zip(*edges)
            graph=coo_matrix((v,(i,j)),shape=(len(yx),len(yx))).tocsr()
            ends=np.flatnonzero(np.diff(graph.indptr)==1)
            if not 2<=len(ends)<=8:
                continue
            ds,parents=dijkstra(graph,indices=ends,return_predecessors=True)
            ai,bi=np.unravel_index(np.where(np.isfinite(ds[:,ends]),ds[:,ends],-1).argmax(),(len(ends),len(ends)))
            a,b=ends[ai],ends[bi]
            if ds[ai,b]<105:
                continue
            path=[b]
            while path[-1]!=a:
                path.append(parents[ai,path[-1]])
            xy=yx[path,::-1]
            if xy[0,1]>xy[-1,1]:
                xy=xy[::-1]
            strip=build_cpr(xy,{"centerline_sigma":3})
            p=map_coordinates(m.astype(float),strip.xy[...,::-1].transpose(2,0,1),order=1)
            valid=p[:,31]>.5
            lines=[]
            for r in np.flatnonzero(valid):
                k=np.flatnonzero(p[r,:32]<.5)
                l=np.flatnonzero(p[r,31:]<.5)+31
                if len(k) and len(l):
                    lines.append((r,k[-1]+.5,l[0]-.5))
            if len(lines)<.6*len(strip.xy):
                continue
            r,l,u=np.asarray(lines).T
            out.append(dict(image=str((folder/"images"/ir["file_name"]).resolve()),
                            case_id=f"arcade:{split}:{ir['id']}",sequence_id="unknown",vessel_id=str(row["id"]),
                            frame_id=str(ir["id"]),stage="ss",split=split,main=xy[[0,-1]].tolist(),lesions=[],
                            left_xy=strip.to_image(r,l).tolist(),right_xy=strip.to_image(r,u).tolist(),
                            spacing_mm_xy=None,prompt_source="oracle",label_source="ARCADE SYNTAX integer polygon proxy"))
            processed+=1
    validate_groups(out)
    if not out:
        raise ValueError("no sufficiently long valid ARCADE single-vessel objects")
    output.write_text(json.dumps(out,indent=2),encoding="utf-8")


def dataset(cfg):
    if cfg.get("manifest"):
        return load_manifest(cfg["manifest"])
    if cfg.get("source")!="synthetic":
        raise ValueError("set manifest or explicitly select synthetic")
    return make_records(cfg["seed"],cfg.get("groups",5))
