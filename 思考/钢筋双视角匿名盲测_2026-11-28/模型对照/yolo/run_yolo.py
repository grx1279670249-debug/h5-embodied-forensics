import json
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.predict import YOLOEVPSegPredictor

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent.parent / "blind_pair_nov28_v1/reframed/public"
WEIGHTS = ROOT / "yoloe-11s-seg.pt"
W, H = 840, 672


def as_list(x):
    return np.round(np.asarray(x, dtype=float), 3).tolist()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def px(point):
    return tuple(np.rint(point).astype(int).tolist())


def marker(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (17, 145, 160), (40, 255, 255))
    rings = cv2.HoughCircles(yellow, cv2.HOUGH_GRADIENT, 1, 5, param1=70,
                             param2=9, minRadius=5, maxRadius=48)
    proposals = [] if rings is None else rings[0].tolist()
    for curve in cv2.findContours(yellow, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), r = cv2.minEnclosingCircle(curve)
        if 5 <= r <= 48:
            proposals.append([x, y, r])
    a = np.arange(72) * (2 * np.pi / 72)
    best = None
    for x, y, rad in proposals:
        norms = np.arange(-2, 3)[:, None] + rad
        xs = np.clip(np.rint(x + norms * np.cos(a)).astype(int), 0, W - 1)
        ys = np.clip(np.rint(y + norms * np.sin(a)).astype(int), 0, H - 1)
        coverage = (yellow[ys, xs] > 0).any(axis=0).mean()
        xs = np.clip(np.rint(x + rad * 0.55 * np.cos(a)).astype(int), 0, W - 1)
        ys = np.clip(np.rint(y + rad * 0.55 * np.sin(a)).astype(int), 0, H - 1)
        interior = (yellow[ys, xs] > 0).mean()
        score = coverage - 0.5 * interior
        if best is None or score > best[0]:
            best = (score, np.array([x, y]), float(rad))
    if best is None or best[0] < 0.60:
        raise ValueError("public marker was unreadable")
    # Clear annotation from the reference for visual prompting and exclude nearby SIFT support.
    dilated = cv2.dilate(yellow, np.ones((5, 5), np.uint8))
    cleaned = cv2.inpaint(frame, dilated, 4, cv2.INPAINT_TELEA)
    return best[1], cleaned, dilated, {"center": as_list(best[1]), "radius": best[2], "ring_score": best[0]}


def features(image, exclusion=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.015)
    features, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    keep = list(range(len(features)))
    if exclusion is not None:
        distance = cv2.distanceTransform(255 - exclusion, cv2.DIST_L2, 5)
        keep = [i for i, f in enumerate(features) if distance[px(f.pt)[1], px(f.pt)[0]] >= max(3, 1.5*f.size)]
    return np.array([features[i].pt for i in keep], np.float32).reshape(-1, 2), desc[keep]


def ratio(d1, d2):
    if len(d1) < 2 or len(d2) < 2:
        return {}
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    return {pair[0].queryIdx: pair[0].trainIdx for pair in pairs
            if len(pair) == 2 and pair[0].distance < .80 * pair[1].distance}


def match_surface(ref, target, exclusion, anchor):
    k1, d1 = features(ref, exclusion)
    k2, d2 = features(target)
    fwd, rev = ratio(d1, d2), ratio(d2, d1)
    # Uniqueness in spatial coordinates avoids duplicate orientations at one physical keypoint.
    used, pairs = set(), []
    for i, j in fwd.items():
        if rev.get(j) == i:
            key = tuple(np.rint(k1[i] / 2).astype(int)) + tuple(np.rint(k2[j] / 2).astype(int))
            if key not in used:
                used.add(key)
                pairs.append((i, j))
    diag = {"reference_features": len(k1), "target_features": len(k2), "mutual": len(pairs)}
    geom = None
    if pairs:
        xy1 = np.array([k1[i] for i, j in pairs], np.float32)
        xy2 = np.array([k2[j] for i, j in pairs], np.float32)
        sel = np.linalg.norm(xy1 - anchor, axis=1) <= 120
        xy1, xy2 = xy1[sel], xy2[sel]
        diag["local_count"] = len(xy1)
        if len(xy1) >= 4:
            affine, inliers = cv2.estimateAffine2D(xy1, xy2, method=cv2.RANSAC,
                ransacReprojThreshold=3.5, maxIters=6000, confidence=.999, refineIters=15)
            if affine is not None:
                a, b = xy1[inliers.ravel() != 0], xy2[inliers.ravel() != 0]
                pt = affine @ np.r_[anchor, 1.]
                singular = np.linalg.svd(affine[:, :2], compute_uv=False)
                err = np.linalg.norm(a @ affine[:, :2].T + affine[:, 2] - b, axis=1)
                # A nearby on-rod correspondence must bracket/anchor the physical marked neighbourhood.
                narrow = (abs(a[:, 0]-anchor[0]) <= 14) & (abs(a[:, 1]-anchor[1]) <= 35)
                nearest = float(np.linalg.norm(a - anchor, axis=1).min())
                inside = cv2.pointPolygonTest(cv2.convexHull(a), tuple(anchor.astype(float)), True)
                agreement = len(a)/len(xy1)
                geometry_ok = bool(len(a) >= 5 and agreement >= .40 and
                    singular.min() >= .40 and singular.max() <= 2.5 and np.linalg.det(affine[:, :2]) > 0 and
                    np.median(err) <= 2.5 and nearest <= 32 and narrow.any() and inside >= -6 and
                    0 <= pt[0] < W and 0 <= pt[1] < H)
                # Pixel patch validates transport of actual (uninpainted) surface texture at P.
                # Compare after local affine warp in reference coordinates, excluding all annotations.
                warped = cv2.warpAffine(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), affine, (W,H),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                y, x = np.ogrid[:H,:W]
                crop = (abs(x-anchor[0])<=8) & (abs(y-anchor[1])<=14) & (exclusion==0)
                va = cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)[crop].astype(float)
                vb = warped[crop].astype(float)
                cor = float(np.corrcoef(va,vb)[0,1]) if len(va)>=75 and min(va.std(),vb.std())>=4 else None
                diag.update(affine=as_list(affine), xy_reference_inliers=as_list(a), xy_target_inliers=as_list(b),
                            inliers=len(a), fraction=agreement, near_on_axis=int(narrow.sum()), nearest_px=nearest,
                            hull_signed_px=float(inside), singular_values=as_list(singular),
                            median_error_px=float(np.median(err)), proposed_point=as_list(pt), patch_n=int(len(va)),
                            patch_ncc=cor, geometry_ok=geometry_ok)
                geom = (pt, geometry_ok and cor is not None and cor>=.55)
    return geom, diag


def runs(row):
    idx = np.flatnonzero(row)
    return [] if not len(idx) else np.split(idx, np.where(np.diff(idx)>1)[0]+1)


def near_run(row, x, jump):
    options = []
    for run in runs(row):
        if 3 <= len(run) <= 42:
            mid = (int(run[0])+int(run[-1]))/2
            if abs(mid-x)<=jump:
                options.append((abs(mid-x), mid, len(run)))
    options.sort()
    if len(options)>1 and options[1][0]-options[0][0]<=2:
        return None
    return options[0][1:] if options else None


def assign(masks, confs, pt):
    accepted, rows = [], []
    for i, (m, conf) in enumerate(zip(masks, confs)):
        yy, xx = np.where(m)
        d = float(np.sqrt(np.min((xx-pt[0])**2 + (yy-pt[1])**2))) if len(yy) else None
        local = near_run(m[np.clip(round(pt[1]),0,H-1)],pt[0],22)
        longitudinal = False
        if local is not None:
            center,width=local
            extent=[]
            for step in [-1,1]:
                xc=center
                length=0
                for offset in range(1,23):
                    y=round(pt[1])+step*offset
                    if y<0 or y>=H: break
                    rr=near_run(m[y],xc,5)
                    if rr is None: break
                    xc=rr[0]
                    length+=1
                extent.append(length)
            longitudinal = bool(min(extent)>=10 and sum(extent)>=30)
        ok = bool(conf>=.05 and d is not None and d<=3 and local is not None and longitudinal)
        rows.append({"candidate":i, "confidence":float(conf), "area":len(yy), "point_distance":d,
                     "local_run_center_width":local, "nearby_vertical_continuity":longitudinal, "eligible":ok})
        if ok:
            accepted.append(i)
    return (accepted[0] if len(accepted)==1 else None), rows


def tie_levels(image, ys, xs, yanchor):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray, 45, 130)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,30,minLineLength=45,maxLineGap=8)
    hits=[]
    for x1,y1,x2,y2 in ([] if lines is None else lines[:,0]):
        dx=x2-x1
        if not dx or abs((y2-y1)/dx)>.55: continue
        y=(y1+y2)/2
        for _ in range(3):
            x=np.interp(y,ys,xs)
            y=y1+(x-x1)*(y2-y1)/dx
        if ys[0]<=y<=ys[-1] and min(x1,x2)+7<=x<=max(x1,x2)-7:
            hits.append((float(y),float((y2-y1)/dx),float(min(x1,x2)),float(max(x1,x2))))
    # A pair of long, parallel and overlapping edges is a possible transverse tie.
    levels=[]
    for i,(y1,s1,a1,b1) in enumerate(hits):
        for y2,s2,a2,b2 in hits[i+1:]:
            if 3<=abs(y1-y2)<=16 and abs(s1-s2)<=.08 and min(b1,b2)-max(a1,a2)>=35:
                levels.append((y1+y2)/2)
    up=[y for y in levels if yanchor-200<=y<=yanchor-15]
    below=[y for y in levels if yanchor+15<=y<=yanchor+200]
    return max(up) if up else None, min(below) if below else None, sorted(set(round(y,2) for y in levels))


def shape_between_ties(mask, image, pt):
    y0=round(pt[1])
    first=near_run(mask[y0],pt[0],22)
    trace={y0:first}
    for sign in [-1,1]:
        xc=first[0]
        gap=0
        for y in range(y0+sign, -1 if sign==-1 else H,sign):
            rr=near_run(mask[y],xc,5+gap)
            if rr is None:
                gap+=1
                if gap>5: break
            else:
                trace[y]=rr
                xc, gap = rr[0], 0
    ys=np.array(sorted(trace))
    xs=np.array([trace[y][0] for y in ys])
    top,bottom,levels=tie_levels(image,ys,xs,y0)
    diag={"trace_yx_width":[[int(y),float(trace[y][0]),int(trace[y][1])] for y in ys],
          "tie_proxy_levels":levels,"bracketing_ties":[top,bottom]}
    if top is None or bottom is None or bottom-top<40:
        return "unresolved",diag
    use=(ys>=top)&(ys<=bottom)
    frac=use.sum()/(bottom-top+1)
    y=ys[use]; x=xs[use]
    width=np.median([trace[v][1] for v in y])
    if frac<.85 or len(y)<20: return "unresolved", diag
    # Three-row neighbourhood median reduces isolated mask edge jitter.
    x=np.array([np.median(x[max(0,i-2):i+3]) for i in range(len(x))])
    chord = np.hypot(x[-1]-x[0],y[-1]-y[0])
    deviation=np.abs((x[-1]-x[0])*(y-y[0])-(y[-1]-y[0])*(x-x[0]))/chord
    sag=float(np.percentile(deviation,90))
    diag.update(sag90=sag, chord=float(chord),width=float(width),coverage=float(frac))
    if sag>=max(4,.06*chord,.45*width): return "bent",diag
    if sag<=max(2,.022*chord) and sag<=.35*width: return "straight",diag
    return "unresolved",diag


def process(case):
    out=ROOT/case
    out.mkdir(exist_ok=True)
    inputs=[PUBLIC/case/name for name in ("first_marked.png","side.png")]
    ref,target=[cv2.imread(str(p)) for p in inputs]
    assert all(f is not None and f.shape[:2]==(H,W) for f in [ref,target])
    anchor, cleaned, exclude, mark=marker(ref)
    bbox=np.array([[max(0,anchor[0]-12),max(0,anchor[1]-52),
                    min(W,anchor[0]+12),min(H,anchor[1]+52)]],np.float32)
    model=YOLOE(str(WEIGHTS))
    det=model.predict(source=target, refer_image=cleaned,
            visual_prompts={"bboxes":bbox,"cls":np.array([0],np.int64)},
            predictor=YOLOEVPSegPredictor,imgsz=832,conf=.015,iou=.6,max_det=50,retina_masks=True,
            device=0,verbose=True,save=False)[0]
    confs=det.boxes.conf.cpu().tolist()
    masks=[] if det.masks is None else [x>0.5 for x in det.masks.data.cpu().numpy()]
    assert len(masks)==len(confs) and all(m.shape==(H,W) for m in masks)
    np.savez_compressed(out/"masks.npz", masks=np.array(masks,dtype=np.uint8).reshape((-1,H,W)))
    geom, match=match_surface(cleaned,target,exclude,anchor)
    diag={"files":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
          "marker":mark, "prompt_box":as_list(bbox), "boxes":as_list(det.boxes.xyxy.cpu().numpy()),
          "confs":confs,"yolo_speed_ms":det.speed, "sift":match}
    assigned=None
    if geom is not None:
        assigned, diag["mask_assignment"]=assign(masks,confs,geom[0])
    combined_ok=bool(geom is not None and geom[1] and assigned is not None)
    point=None; shape="unresolved"
    if combined_ok:
        point=[round(geom[0][0]*1000/W,2),round(geom[0][1]*1000/H,2)]
        shape,diag["shape"]=shape_between_ties(masks[assigned],target,geom[0])
    why=[f"YOLOE 视觉提示输出 {len(masks)} 个侧图候选。",f"双向 SIFT 近点匹配 {match.get('local_count',0)} 个，局部仿射内点 {match.get('inliers',0)} 个。"]
    if geom is None: why+=["缺少可估计表面点的局部几何。"]
    elif not geom[1]: why+=["近点几何或局部纹理复核未通过。"]
    if geom is not None and assigned is None: why+=["预测点处未找到唯一合格的纵向细杆掩膜。"]
    if combined_ok:
        why+=[f"唯一对应掩膜编号 {assigned}。"]
        if shape=="unresolved": why+=["横箍之间的同筋中心线证据未达到形态判定门槛。"]
        else: why+=["按上下横箍候选之间的掩膜中心线偏离弦线量判定。"]
    row={"visibility":"visible" if combined_ok else "uncertain","point":point,"shape":shape,"reason":"".join(why)}
    diag["assigned"]=assigned;diag["submission"]=row
    dump(out/"diagnostics.json",diag)
    overlay=target.copy()
    for i,m in enumerate(masks):
        color=tuple(int(v) for v in np.random.default_rng(i).integers(40,240,size=3))
        contours=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(overlay,contours,-1,color,1)
        rect=det.boxes.xyxy[i].cpu().numpy()
        cv2.putText(overlay,f"{i} {confs[i]:.2f}",px(rect[:2]+[3,13]),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    if geom is not None:
        cv2.drawMarker(overlay,px(geom[0]),(255,0,255),cv2.MARKER_CROSS,15,2)
    for xy in match.get("xy_target_inliers",[]):
        cv2.circle(overlay,px(xy),3,(255,255,0),1)
    if "shape" in diag:
        rows=diag["shape"]["trace_yx_width"]
        cv2.polylines(overlay,[np.int32([[x,y] for y,x,w in rows])],False,(0,255,0),2)
    cv2.imwrite(str(out/"side_candidates_and_geometry.png"),overlay)
    prompt_view=ref.copy()
    cv2.rectangle(prompt_view,px(bbox[0,:2]),px(bbox[0,2:]),(255,0,255),2)
    for xy in match.get("xy_reference_inliers",[]):
        cv2.circle(prompt_view,px(xy),3,(255,255,0),1)
    cv2.imwrite(str(out/"reference_prompt.png"),prompt_view)
    print(case,json.dumps(row,ensure_ascii=False),flush=True)
    return row


if __name__=="__main__":
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1128);np.random.seed(1128);torch.manual_seed(1128)
    print("DEVICE",torch.cuda.get_device_name(0),"TORCH",torch.__version__,
          "YOLO",ultralytics.__version__,"OPENCV",cv2.__version__,flush=True)
    answers={case:process(case) for case in ["K","M"]}
    dump(ROOT/"yolo_answers.json",{"condition":"yolo","cases":answers})
