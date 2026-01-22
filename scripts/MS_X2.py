# scripts/run_compact.py
import json
from pathlib import Path

import numpy as np
import trimesh
import pyvista as pv

from CLUMP import GenerateClump_Euclidean_3D # If set rMax_ratio, extended model will run

def trimesh_to_pyvista(tm: trimesh.Trimesh) -> pv.PolyData:
    """Convert trimesh.Trimesh -> pyvista.PolyData safely."""
    faces = tm.faces.astype(np.int64)
    # pyvista face format: [3, i0, i1, i2, 3, j0, j1, j2, ...]
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(tm.vertices, faces_pv)


def spheres_from_clump_object(clump):
    """
    CLUMP 소스(0.3.x) 기준:
      clump.positions : (M,3)
      clump.radii     : (M,1) 또는 (M,)
    """
    if hasattr(clump, "positions") and hasattr(clump, "radii"):
        xyz = np.asarray(clump.positions, dtype=float)
        r = np.asarray(clump.radii, dtype=float).reshape(-1)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"clump.positions shape unexpected: {xyz.shape}")
        if r.shape[0] != xyz.shape[0]:
            raise ValueError(f"positions/radii length mismatch: {xyz.shape[0]} vs {r.shape[0]}")
        return xyz, r
    raise AttributeError("This CLUMP build does not expose (positions, radii).")


cfg = json.loads(Path("params.json").read_text(encoding="utf-8"))
g, c = cfg["geometry"], cfg["clump"]

# ---- 1) make irregular ellipsoid STL (compact) ----
L = float(g["L"])
I = float(g["I_over_L"]) * L
S = float(g["S_over_I"]) * I
sub = int(g.get("subdivisions", 4))
rnd = float(g.get("randomness", 0.12))
bias = float(g.get("bias", 1.5))
seed = int(g.get("seed", 1234))

stl = Path(g.get("stl_out", "outputs/ellipsoid_irregular.stl"))
stl.parent.mkdir(parents=True, exist_ok=True)

m = trimesh.creation.icosphere(subdivisions=sub, radius=1.0)
v = m.vertices * np.array([L, I, S], dtype=float)
u = np.random.default_rng(seed).random(len(v)) ** bias
m.vertices = v * (1.0 - rnd * u)[:, None]  # inward-only
m.export(stl.as_posix())
print("[OK] STL:", stl, "watertight=", m.is_watertight)

# ---- 2) run CLUMP (compact) ----
mesh, clump = GenerateClump_Euclidean_3D(
    stl.as_posix(),
    int(c["N"]),
    float(c.get("rMin", 0.5)),
    int(c.get("div", 120)),
    float(c.get("overlap", 0.6)),
    output=c.get("output", "outputs/clump_output.txt"),
    outputVTK=c.get("outputVTK", "outputs/clump_output.vtk"),
    visualise=bool(c.get("visualise", True)),
    rMax_ratio=float(c.get("rMax_ratio", 0.3)),
)

print("[OK] CLUMP outputs:", c.get("output"), c.get("outputVTK"))
print("[INFO] numSpheres =", getattr(clump, "numSpheres", "N/A"))

# ---- 3) extract sphere data directly from CLUMP clump object (source-based) ----
xyz, r = spheres_from_clump_object(clump)

# (선택) [x y z r] 저장 (CLUMP 출력과 동일 컨셉)
balls_txt = Path(c.get("balls_txt", "outputs/balls_xyzr.txt"))
balls_txt.parent.mkdir(parents=True, exist_ok=True)
np.savetxt(balls_txt.as_posix(), np.column_stack([xyz, r]), fmt="%.8g")
print("[OK] saved:", balls_txt)

# 260119
# ---- largest inscribed sphere from clump class ----
r_in = float(clump.maxRadius)  # == max(clump.radii)
D_in = 2.0 * r_in
print(f"          ")
print(f"[INSCRIBED] D_in={D_in:.6g}")

# ---- get circumscribing sphere
#import trimesh
#import numpy as np

center, r_out = trimesh.nsphere.minimum_nsphere(mesh)   # mesh: trimesh.Trimesh
D_out = 2*r_out
sphericity = float(np.sqrt(abs(D_in / D_out)))  # Calculated based on Riley (1941)
print(f"[CIRCUMSCRIBED] D_out={D_out:.6g}")

# --- Calculate roundness based on Wadell (1932)
#import numpy as np

def wadell_roundness_from_radii(r):
    r = np.asarray(r).reshape(-1)
    r_in = r.max()          # largest inscribed (proxy)
    R1 = (r / r_in).mean()  # Wadell 1932 (first)
    R2 = 1.0 / (r_in / r).mean()  # Wadell 1932 (second)
    return R1, R2, r_in, 2.0 * r_in

# usage:
R1, R2, r_in, Di = wadell_roundness_from_radii(r)
print(f"          ")
print(f"Roundness by Wadell(1932)=R1, R2")
print(f"R1={R1:.6g}, R2={R2:.6g}, r_in={r_in:.6g}, Di={Di:.6g}")
print(f"Sphericity by Riley(1941)={sphericity:.6g}")
print(f"          ")
# ---- interactive render: target opacity + balls single color with shading (no floor) ----
target = trimesh_to_pyvista(mesh)

pts = pv.PolyData(xyz)
pts["radius"] = r
glyph = pts.glyph(
    scale="radius",
    factor=1.0,
    geom=pv.Sphere(radius=1.0, theta_resolution=48, phi_resolution=48),
)

p = pv.Plotter(lighting="three lights", window_size=(1400, 1000))

# 1) target STL/mesh: opacity만 낮추기
p.add_mesh(target, opacity=0.40, color="yellow", smooth_shading=True, show_edges=False, ambient=0.10, diffuse=0.85, specular=0.35,specular_power=40)

p.add_mesh(
    target,
    style="wireframe",
    color="darkgray",
    line_width=2.0,
    opacity=0.7,      # wireframe만 살짝 연하게
)

# 2) balls: 한 가지 색 + 불투명 + 음영(조명) 강조
p.add_mesh(
    glyph,
    color="steelblue",       # ✅ balls 단색 (원하시는 색으로 변경)
    opacity=1.0,             # ✅ balls 불투명
    smooth_shading=True,     # ✅ 표면 음영 부드럽게
    lighting=True,
    ambient=0.10,            # 주변광(너무 높이면 밋밋)
    diffuse=0.85,            # 확산광(기본 음영)
    specular=0.35,           # 반사광(하이라이트)
    specular_power=40,       # 하이라이트 집중도
)

# (선택) EDL은 “그림자”가 아니라 윤곽/깊이감을 더해줍니다.
# p.enable_eye_dome_lighting()

# ---- add circumscribing sphere to PyVista scene ----
circ = pv.Sphere(
    radius=float(r_out),
    center=tuple(center),
    theta_resolution=96,
    phi_resolution=96,
)

# 반투명 표면
p.add_mesh(
    circ,
    opacity=0.15,
    color="white",
    smooth_shading=True,
    lighting=True,
)

# (선택) 외접구 윤곽선(와이어프레임)도 같이
p.add_mesh(
    circ,
    style="wireframe",
    color="white",
    line_width=1.5,
    opacity=0.6,
)

# (선택) 중심점 표시
p.add_mesh(
    pv.PolyData(np.array(center, dtype=float).reshape(1, 3)),
    color="red",
    point_size=12,
    render_points_as_spheres=True,
)

p.add_axes()
p.show_grid()
p.view_isometric()
p.show()
