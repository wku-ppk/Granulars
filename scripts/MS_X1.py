import os, json, math, numpy as np, trimesh
from trimesh.exchange import stl
from trimesh.proximity import ProximityQuery

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(os.path.join(R, "ellipsoid_params.json"), encoding="utf-8"))
cfg = cfg if isinstance(cfg, list) else [cfg]

def sd_cap(max_faces, sd):
    if not max_faces:
        return sd
    mf = float(max_faces)
    if mf < 20:
        return 0
    return min(sd, max(0, int(math.floor(math.log(mf / 20.0, 4)))))

def axes(c):
    L = float(c.get("Lmax", 1.0))
    if c.get("mode") == "ef":
        e, f = map(float, c["ef"])
        return np.array([L, e * L, f * e * L], float)  # (L,I,S)
    a = np.array(list(map(float, c["axes"])), float)
    a = a * (L / a.max())
    a.sort()
    return a[::-1]

def shade_faces(m, rgb=(180,180,180), alpha=80, light=(1,1,2), ambient=0.30):
    m = m.copy()
    try:
        m.fix_normals()
    except Exception:
        pass
    L = np.array(light, float); L /= np.linalg.norm(L)
    inten = np.clip(m.face_normals @ L, 0, 1)
    inten = ambient + (1 - ambient) * inten
    fc = np.empty((len(m.faces), 4), np.uint8)
    fc[:,0] = np.clip(rgb[0] * inten, 0, 255)
    fc[:,1] = np.clip(rgb[1] * inten, 0, 255)
    fc[:,2] = np.clip(rgb[2] * inten, 0, 255)
    fc[:,3] = np.uint8(alpha)
    m.visual.face_colors = fc
    return m

def show_scene(mesh, C, Rr, v):
    ge = []

    a = int(v.get("mesh_alpha", 0))
    if a > 0:
        ge.append(shade_faces(mesh, alpha=a))

    if v.get("show_edges", True):
        ec = np.array(v.get("edge_rgba", [0,0,0,180]), np.uint8)
        stride = max(1, int(v.get("edge_stride", 1)))
        edges = mesh.edges_unique[::stride]
        seg = mesh.vertices[edges]
        p = trimesh.load_path(seg)
        p.colors = np.tile(ec, (len(p.entities), 1))
        ge.append(p)

    if len(Rr):
        bc = np.array(v.get("ball_rgba", [30,120,255,120]), np.uint8)
        sd = int(v.get("ball_subdiv", 2))
        cap = int(v.get("show_ball_max", len(Rr)))
        balls = []
        for (x,y,z), r in zip(C[:cap], Rr[:cap]):
            s = trimesh.creation.icosphere(subdivisions=sd, radius=float(r))
            s.apply_translation([float(x), float(y), float(z)])
            balls.append(shade_faces(s, rgb=tuple(map(int, bc[:3])), alpha=int(bc[3]),
                                     light=(1,1,2), ambient=0.18))
        ge.append(trimesh.util.concatenate(balls))

    trimesh.Scene(ge).show()

def irregular_inward(mesh, amp=0.03, seed=None):
    if not amp or amp <= 0:
        return mesh
    m = mesh.copy()
    rng = np.random.default_rng(seed)
    try:
        m.fix_normals()
    except Exception:
        pass
    nrm = m.vertex_normals
    ext = np.ptp(m.bounds, axis=0)
    base = 0.5 * float(np.min(ext))
    disp = rng.random(len(m.vertices)) * (float(amp) * base)
    m.vertices = m.vertices - nrm * disp[:, None]
    try:
        m.fix_normals()
    except Exception:
        pass
    return m

def make_psd_radii(rng, burn, maxb):
    psd = burn.get("psd", None)
    if not isinstance(psd, dict):
        return None

    dist = str(psd.get("dist", "lognormal")).lower()
    clip_min = float(psd.get("clip_min", burn.get("rmin", 0.1)))
    clip_max = float(psd.get("clip_max", 1e9))

    if dist == "lognormal":
        med = float(psd.get("median", 0.8))
        sig = float(psd.get("sigma", 0.5))
        r = rng.lognormal(mean=math.log(max(1e-12, med)), sigma=max(1e-12, sig), size=maxb)
    elif dist == "uniform":
        lo = float(psd.get("lo", clip_min)); hi = float(psd.get("hi", clip_max))
        r = rng.uniform(lo, hi, size=maxb)
    elif dist == "fixed":
        arr = psd.get("values", [])
        r = np.array(arr, float)
        if len(r) < maxb:
            r = np.pad(r, (0, maxb - len(r)), mode="edge")
    else:
        return None

    r = np.clip(r, clip_min, clip_max)
    r = np.sort(r)[::-1]  # big -> small
    return r

def greedy_pack_mesh_debug(mesh, burn):
    rng = np.random.default_rng(burn.get("seed", None))
    pq = ProximityQuery(mesh)

    maxb     = int(burn.get("max_balls", 30))
    k        = int(burn.get("cand_per_iter", 30000))
    rmin     = float(burn.get("rmin", 0.2))
    rmax     = burn.get("rmax", None)
    rmax     = float(rmax) if rmax is not None else None

    safety   = float(burn.get("safety", 0.999))
    overlap  = float(burn.get("overlap", 0.0))     # 0=no overlap
    wall_gap = float(burn.get("wall_gap", 0.0))
    bias     = str(burn.get("bias", "uniform")).lower()

    # 내포(한 공이 다른 공 안에 완전히 들어가는 것) 금지 여유
    nest_gap = float(burn.get("nest_gap", 0.0))
    if nest_gap <= 0:
        nest_gap = 0.05 * rmin

    want = make_psd_radii(rng, burn, maxb)

    lo, hi = mesh.bounds
    C, Rr = [], []

    # signed_distance 부호 자동 판정
    s0 = float(pq.signed_distance(np.array([[0.0, 0.0, 0.0]]))[0])
    inside_is_negative = (s0 < 0.0)
    print(f"  [debug] signed_distance(origin) = {s0:.6g}  -> inside_is_negative={inside_is_negative}")

    def depth_from_sd(sd):
        if inside_is_negative:
            return np.maximum(0.0, -sd)
        else:
            return np.maximum(0.0, sd)

    denom = max(1e-12, (1.0 - overlap))
    print(f"  [debug] params: maxb={maxb}, k={k}, rmin={rmin}, rmax={rmax}, safety={safety}, wall_gap={wall_gap}, overlap={overlap}, denom(1-overlap)={denom}, nest_gap={nest_gap}, bias={bias}")
    if want is not None:
        print(f"  [debug] PSD targets (first 10): {np.array2string(want[:min(10,len(want))], precision=3)}")

    for it in range(maxb):
        X = rng.uniform(lo, hi, size=(k * 3, 3))

        if bias == "center":
            X *= 0.7
        elif bias == "surface":
            X *= 1.2

        sd = pq.signed_distance(X)
        depth = depth_from_sd(sd)

        inside_mask = depth > 0.0
        Xin = X[inside_mask]
        din = depth[inside_mask]

        if len(Xin) == 0:
            print(f"  [it={it}] inside candidates: 0 -> break")
            break

        if len(Xin) > k:
            Xin = Xin[:k]
            din = din[:k]

        # 벽 제약으로 가능한 최대 반지름(상한)
        high = safety * din - wall_gap
        high = np.maximum(0.0, high)
        if rmax is not None:
            high = np.minimum(high, rmax)

        dq = np.quantile(din,  [0.0, 0.5, 0.9, 0.99, 1.0])
        hq = np.quantile(high, [0.0, 0.5, 0.9, 0.99, 1.0])
        print(f"  [it={it}] inside={len(Xin):5d} | depth q={dq} | high(wall) q={hq}")

        if np.all(high <= 0.0):
            print(f"  [it={it}] high all zero after wall constraint. (wall_gap too big?) break")
            break

        # 각 후보의 허용 반지름 구간 [low, high] 계산
        low = np.zeros(len(high), float)

        if len(Rr):
            Cc = np.array(C, float)
            Ri = np.array(Rr, float)
            dmat = np.linalg.norm(Xin[:, None, :] - Cc[None, :, :], axis=2)

            # (A) overlap 허용을 반영한 '최대' 반지름 상한
            cap_overlap = (dmat / denom) - Ri[None, :]
            high = np.minimum(high, cap_overlap.min(axis=1))

            # (B) 내포 금지: d > |Ri - Rnew| + nest_gap
            #  -> Rnew > (Ri - d) + nest_gap
            #  -> Rnew < (d + Ri) - nest_gap
            low_nest  = (Ri[None, :] - dmat) + nest_gap
            high_nest = (dmat + Ri[None, :]) - nest_gap

            low  = np.maximum(low,  np.max(low_nest,  axis=1))
            high = np.minimum(high, np.min(high_nest, axis=1))

            # 음수/역전 정리
            low = np.maximum(0.0, low)
            feasible = high >= low

            print(f"  [it={it}] after ball constraints: feasible={feasible.sum()} / {len(feasible)} | high(max)={high.max():.4g} low(min/med/max)={low.min():.4g}/{np.median(low):.4g}/{low.max():.4g}")

            if not np.any(feasible):
                print(f"  [it={it}] no feasible candidates -> break")
                break

            # infeasible는 high=0으로 제거
            high = np.where(feasible, high, 0.0)
            low  = np.where(feasible, low, 0.0)

        # --- 선택 ---
        if want is not None:
            target = float(want[it]) if it < len(want) else float(want[-1])

            # ⭐ 핵심 수정: target이 [low, high] 범위에 들어오는 후보만 허용
            ok = np.where((high >= target) & (low <= target))[0]

            if len(ok) == 0:
                # target 불가능하면, 가능한 후보 중 "high가 가장 큰" 곳에 'high'로 넣음
                j = int(np.argmax(high))
                Rnew = float(high[j])
                reason = f"PSD target {target} infeasible -> take max high"
            else:
                # target 가능한 후보 중, 여유(high)가 가장 큰 후보를 선택
                j = int(ok[np.argmax(high[ok])])
                Rnew = target
                reason = f"PSD target {target} feasible"
        else:
            j = int(np.argmax(high))
            Rnew = float(high[j])
            reason = "no PSD -> take max high"

        print(f"  [it={it}] pick: Rnew={Rnew:.6g} | reason={reason}")

        if Rnew < rmin:
            print(f"  [it={it}] Rnew < rmin -> break")
            break

        C.append(Xin[j].copy())
        Rr.append(Rnew)

        if it == 0:
            print(f"  [pack] first ball placed: R≈{Rnew:.6g}, center={C[-1]}")

    return np.array(C, float), np.array(Rr, float)

# -------------------------
# main
# -------------------------
for idx, c in enumerate(cfg, 1):
    A = axes(c)
    sd = sd_cap(c.get("max_faces"), int(c.get("subdiv", 1)))

    mesh = trimesh.creation.icosphere(subdivisions=sd, radius=1.0)
    mesh.apply_scale(A)

    irr = c.get("irregular", {}) or {}
    mesh = irregular_inward(mesh, amp=float(irr.get("amp", 0.0)), seed=irr.get("seed", None))

    try:
        mesh.fix_normals()
    except Exception:
        pass

    print(f"{idx} {c.get('name','')} -> creating mesh: axes={tuple(map(float,A))}, faces={len(mesh.faces)}, watertight={mesh.is_watertight}")

    out = os.path.join(R, c.get("out", f"{c.get('name','ell')}.stl"))
    if c.get("ascii"):
        open(out, "w", encoding="utf-8").write(stl.export_stl_ascii(mesh))
    else:
        open(out, "wb").write(stl.export_stl(mesh))
    print(f"  wrote STL: {out}")

    C = np.empty((0,3)); Rr = np.empty((0,))
    burn = c.get("burn", None)
    if burn:
        C, Rr = greedy_pack_mesh_debug(mesh, burn)
        bout = os.path.join(R, c.get("balls_out", f"{c.get('name','ell')}_balls.csv"))
        np.savetxt(bout, np.c_[C, Rr], delimiter=",", header="x,y,z,r", comments="")
        print("  wrote", bout, "| balls:", len(Rr),
              "| R(max/mean/min)=",
              (float(Rr.max()) if len(Rr) else 0.0),
              (float(Rr.mean()) if len(Rr) else 0.0),
              (float(Rr.min()) if len(Rr) else 0.0))

    if c.get("show", False):
        show_scene(mesh, C, Rr, c.get("view", {}) or {})