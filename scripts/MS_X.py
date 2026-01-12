import os, json, math, numpy as np, trimesh
from trimesh.exchange import stl

R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg=json.load(open(os.path.join(R,"ellipsoid_params.json"),encoding="utf-8"))
cfg=cfg if isinstance(cfg,list) else [cfg]

sd_cap=lambda mf,sd: sd if not mf else min(sd, max(0,int(math.floor(math.log(float(mf)/20.0,4)))) if mf>=20 else 0)

def axes(c):
    L=float(c.get("Lmax",1.0))
    if c.get("mode")=="ef":
        e,f=map(float,c["ef"]); return np.array([L,e*L,f*e*L],float)   # (L,I,S)
    a=np.array(list(map(float,c["axes"])),float); a=a*(L/a.max()); a.sort(); return a[::-1]

def shade_faces(m, rgb=(180,180,180), alpha=80, light=(1,1,2), ambient=0.30):
    m=m.copy()
    try: m.fix_normals()
    except: pass
    L=np.array(light,float); L/=np.linalg.norm(L)
    n=m.face_normals
    inten=np.clip(n@L,0,1)
    inten=ambient+(1-ambient)*inten
    fc=np.empty((len(m.faces),4),np.uint8)
    fc[:,0]=np.clip(rgb[0]*inten,0,255)
    fc[:,1]=np.clip(rgb[1]*inten,0,255)
    fc[:,2]=np.clip(rgb[2]*inten,0,255)
    fc[:,3]=np.uint8(alpha)
    m.visual.face_colors=fc
    return m

def burn_mc(L,I,S,b):
    rng=np.random.default_rng(b.get("seed",None))
    A=np.array([L,I,S],float); a2=A*A
    inside=lambda X: ((X/A)**2).sum(1)<=1+1e-12

    exact=bool(b.get("exact_dist",True))
    add0=bool(b.get("include_origin",True))
    k=int(b.get("cand_per_iter",8000))
    over=int(b.get("refill_oversample",40000))

    mix=b.get("mix",{}) or {}
    wG=float(mix.get("global",0.25))
    wV=float(mix.get("void",0.60))
    wS=float(mix.get("shell",0.15))
    ssum=max(1e-12,wG+wV+wS); wG,wV,wS=wG/ssum,wV/ssum,wS/ssum

    shell_last=int(b.get("shell_last",12))
    shell_thick=float(b.get("shell_thick",0.35))

    surf=b.get("surface",{}) or {}
    surf_after=int(surf.get("after",1))
    band=float(surf.get("band",0.05))
    ws=float(surf.get("weight",0.0))

    rmin=float(b.get("rmin",0.1))
    rmax=b.get("rmax"); rmax=float(rmax) if rmax is not None else None
    ov=float(b.get("overlap",0.0))
    sf=float(b.get("safety",0.98))
    maxb=int(b.get("max_balls",200))

    # --- PSD (optional) ---
    psd=b.get("psd",None)
    want=None; psd_after=10**9
    if isinstance(psd,dict):
        psd_after=int(psd.get("after",1))
        dist=str(psd.get("dist","lognormal")).lower()
        cmin=float(psd.get("clip_min",rmin))
        cmax=float(psd.get("clip_max",min(L,I,S)))
        if dist=="lognormal":
            med=float(psd.get("median",0.8))
            sig=float(psd.get("sigma",0.5))
            want=rng.lognormal(mean=math.log(max(1e-12,med)), sigma=max(1e-12,sig), size=maxb)
        elif dist=="uniform":
            lo=float(psd.get("lo",cmin)); hi=float(psd.get("hi",cmax))
            want=rng.uniform(lo,hi,size=maxb)
        elif dist=="fixed":
            arr=psd.get("values",[])
            want=np.array(arr,float)
            if len(want)<maxb: want=np.pad(want,(0,maxb-len(want)),mode="edge")
        if want is not None:
            want=np.clip(want,cmin,cmax)
            want=np.sort(want)[::-1]

    C=[]; Rr=[]

    def dist_to_surface_inside(P,iters=45):
        P=np.asarray(P,float); P=P if P.ndim==2 else P[None,:]
        p2=P*P; n=len(P)
        d=np.zeros(n,float)
        z=np.linalg.norm(P,axis=1)<1e-15
        d[z]=A.min()
        idx=np.where(~z)[0]
        if len(idx)==0: return d
        Pn=P[idx]; p2n=p2[idx]
        eps=1e-12
        lo=np.full(len(idx), -(a2.min())+eps)
        hi=np.zeros(len(idx))
        for _ in range(iters):
            mid=(lo+hi)/2
            t=1.0+mid[:,None]/a2
            F=(p2n/(a2*(t*t))).sum(1)-1.0
            lo=np.where(F>0, mid, lo)
            hi=np.where(F<=0, mid, hi)
        lam=hi
        t=1.0+lam[:,None]/a2
        X=Pn/t
        d[idx]=np.linalg.norm(X-Pn,axis=1)
        return d

    def reject_in_balls(X):
        if not Rr: return X
        ce=float(b.get("center_exclude",1.0))  # 0.6~0.9 권장
        Cc=np.array(C,float)
        # overlap(ov) + center_exclude(ce) 둘 다 반영 (겹침 줄이기 핵심)
        Rv=np.array(Rr,float)*(1.0-ov)*ce
        d2=((X[:,None,:]-Cc[None,:,:])**2).sum(2)
        return X[(d2 > (Rv[None,:]**2)).all(1)]

    def sample_box(m):
        X=rng.uniform([-L,-I,-S],[L,I,S],size=(m,3))
        return X[inside(X)]

    def sample_global(n):
        out=[]
        while sum(len(a) for a in out)<n:
            out.append(reject_in_balls(sample_box(max(over,n*2))))
        return np.vstack(out)[:n] if out else np.empty((0,3))

    def sample_void(n):
        out=[]
        while sum(len(a) for a in out)<n:
            X=sample_box(max(over,n*3))
            X=reject_in_balls(X)
            out.append(X)
        return np.vstack(out)[:n] if out else np.empty((0,3))

    def sample_shell(n):
        if not Rr: return np.empty((0,3))
        m=min(shell_last,len(Rr))
        Cc=np.array(C[-m:],float); Rv=np.array(Rr[-m:],float)
        out=[]
        while sum(len(a) for a in out)<n:
            idx=rng.integers(0,m,size=max(2000,n*2))
            ctr=Cc[idx]; r=Rv[idx]
            u=rng.normal(size=(len(idx),3)); u/=np.linalg.norm(u,axis=1,keepdims=True)
            rr=r + rng.uniform(0.05,shell_thick,size=len(idx))
            X=ctr + u*rr[:,None]
            X=X[inside(X)]
            X=reject_in_balls(X)
            out.append(X)
        return np.vstack(out)[:n] if out else np.empty((0,3))

    def sample_surface_band(n):
        out=[]
        while sum(len(a) for a in out)<n:
            X=sample_box(max(over,n*3))
            X=reject_in_balls(X)
            s=((X/A)**2).sum(1)
            X=X[(s>=1.0-band) & (s<=1.0+1e-12)]
            out.append(X)
        return np.vstack(out)[:n] if out else np.empty((0,3))

    def sample_candidates(n,it):
        ns=int(n*ws) if it>=surf_after else 0
        nr=n-ns
        nG=int(nr*wG); nV=int(nr*wV); nS=nr-nG-nV
        P=np.vstack([
            sample_surface_band(ns) if ns>0 else np.empty((0,3)),
            sample_global(nG), sample_void(nV), sample_shell(nS)
        ])
        if len(P)==0: return P
        rng.shuffle(P,axis=0)
        return P[:n]

    for it in range(maxb):
        P=sample_candidates(k,it)
        if it==0 and add0: P=np.vstack([P,[[0.0,0.0,0.0]]])
        if len(P)==0: break

        d=dist_to_surface_inside(P) if exact else np.linalg.norm(P,axis=1)
        rcap=sf*np.maximum(0.0,d)
        if rmax is not None: rcap=np.minimum(rcap,rmax)

        if want is not None and it>=psd_after:
            rd=float(want[it])
            ok=np.where(rcap>=rd)[0]
            if len(ok):
                j=ok[int(rcap[ok].argmax())]; R=rd
            else:
                j=int(rcap.argmax()); R=float(rcap[j])
        else:
            j=int(rcap.argmax()); R=float(rcap[j])

        if R<=rmin: break
        c=P[j].copy()
        R=min(R,float(rcap[j]))  # cap again

        C.append(c); Rr.append(R)
        if it==0: print(f"  [mc] first R≈{R:.4g} (expect ~{min(L,I,S):.4g})")

    return np.array(C,float), np.array(Rr,float)

def show_scene(mesh,C,Rr,v):
    ge=[]
    a=int(v.get("mesh_alpha",40))
    if a>0:
        ge.append(shade_faces(mesh, rgb=(180,180,180), alpha=a, light=(1,1,2), ambient=0.35))

    if v.get("show_edges",True):
        ec=np.array(v.get("edge_rgba",[0,0,0,160]),np.uint8)
        stride=max(1,int(v.get("edge_stride",1)))
        edges=mesh.edges_unique[::stride]
        seg=mesh.vertices[edges]
        p=trimesh.load_path(seg)
        p.colors=np.tile(ec,(len(p.entities),1))  # per-entity
        ge.append(p)

    if len(C):
        bc=np.array(v.get("ball_rgba",[30,120,255,200]),np.uint8)
        sd=int(v.get("ball_subdiv",2))
        cap=int(v.get("show_ball_max",len(Rr)))
        balls=[]
        for (x,y,z),r in zip(C[:cap],Rr[:cap]):
            s=trimesh.creation.icosphere(subdivisions=sd,radius=float(r))
            s.apply_translation([float(x),float(y),float(z)])
            balls.append(shade_faces(s, rgb=tuple(map(int,bc[:3])), alpha=int(bc[3]),
                                    light=(1,1,2), ambient=0.18))
        ge.append(trimesh.util.concatenate(balls))

    trimesh.Scene(ge).show()

for k,c in enumerate(cfg,1):
    A=axes(c); L,I,S=map(float,A)
    sd=sd_cap(c.get("max_faces"), int(c.get("subdiv",1)))
    mesh=trimesh.creation.icosphere(subdivisions=sd,radius=1.0); mesh.apply_scale(A)

    out=os.path.join(R,c.get("out",f"ellipsoid_{k}.stl"))
    (open(out,"w",encoding="utf-8").write(stl.export_stl_ascii(mesh)) if c.get("ascii")
     else open(out,"wb").write(stl.export_stl(mesh)))
    print(k,c.get("name",""),"->",out,"axes(L,I,S)=",tuple(map(float,A)),
          "faces=",len(mesh.faces),"subdiv=",sd)

    C=np.empty((0,3)); Rr=np.empty((0,))
    b=c.get("burn")
    if b:
        method=str(b.get("method","mc")).lower()
        C,Rr = burn_mc(L,I,S,b) if method=="mc" else (np.empty((0,3)),np.empty((0,)))
        bout=os.path.join(R,c.get("balls_out",f"{c.get('name','ell')}_balls.csv"))
        np.savetxt(bout, np.c_[C,Rr], delimiter=",", header="x,y,z,r", comments="")
        if len(Rr): print("  balls:",len(Rr),"| R(max/mean/min)=",float(Rr.max()),float(Rr.mean()),float(Rr.min()))
        else:       print("  balls: 0  (check rmin/safety/exact_dist)")
        print("  wrote",bout)

    if c.get("show",False):
        show_scene(mesh,C,Rr,c.get("view",{}) or {})