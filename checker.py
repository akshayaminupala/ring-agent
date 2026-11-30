"""Checks whether a ring design can actually be cast.

Builds the mesh, measures it, and gives back a list of problems in plain
English plus a pass/fail.
"""

from __future__ import annotations

import numpy as np
import trimesh

from geometry import EDGE_WALL_FRACTION, build_ring, pavilion_depth_mm, profile_wall_mm

# g/cm^3
DENSITY_G_CM3 = {
    "14k_yellow": 13.1,
    "18k_yellow": 15.6,
    "18k_white": 15.8,
    "platinum": 21.4,   # Pt950
    "silver": 10.36,    # sterling
}

WALL_FAIL, WALL_WARN = 0.7, 1.0
WIDTH_FAIL = 1.5
PRONG_FAIL, PRONG_WARN = 0.7, 0.8
CLEARANCE_WARN = 0.3
HEAD_RATIO_MAX = 3.2

N_SAMPLES = 4000
THIN_PERCENTILE = 1.0  # a few rays always misbehave at sharp corners, so not the raw min
EPS = 1e-4             # start rays a hair inside so they don't hit their own face

GOLD = np.array([212, 175, 55], dtype=float)
RED = np.array([220, 40, 40], dtype=float)


def ray_thickness(mesh: trimesh.Trimesh, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    # Shoot a ray straight into the metal from each point and see how far it
    # goes before coming out the other side. That distance is the wall.
    origins = points - normals * EPS
    dirs = -normals
    locs, ray_idx, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    out = np.full(len(points), np.nan)
    if len(ray_idx):
        out[ray_idx] = np.linalg.norm(locs - origins[ray_idx], axis=1) + EPS
    return out


def band_wall_stats(band: trimesh.Trimesh, p: dict, seed: int = 0) -> dict:
    # I measure the wall two ways.
    # Rays: work on any shape and tell me how thick the band really is overall
    #   (the "structural" wall).
    # Exact profile: catches the thin half-round lip, which is under 1% of the
    #   surface, so the rays basically never see it.
    # For casting I use whichever is thinner, since the metal has to fill
    # the thinnest spot no matter how small it is.
    pts, face_idx = trimesh.sample.sample_surface(band, N_SAMPLES, seed=seed)
    d = ray_thickness(band, pts, band.face_normals[face_idx])
    d = d[np.isfinite(d)]
    structural = float(np.percentile(d, THIN_PERCENTILE))

    h = p["band_width_mm"] / 2.0
    z = np.linspace(-h, h, 2001)
    prof = profile_wall_mm(p, z)
    profile_min = float(prof.min())

    return {
        "min_wall_mm": min(structural, profile_min),
        "structural_wall_mm": structural,
        "profile_min_wall_mm": profile_min,
        "abs_min_ray_wall_mm": float(d.min()),
        "median_wall_mm": float(np.median(d)),
        "thin_width_fraction": float(np.mean(prof < WALL_FAIL)),
        "thin_at_edges": bool(profile_min < structural - 0.01),
    }


def vertex_colors(mesh: trimesh.Trimesh, p: dict, r_out: float) -> tuple[np.ndarray, np.ndarray]:
    # Red where it's too thin, gold where it's fine, a blend in between.
    # Each vertex takes the thinnest face touching it so thin spots don't get
    # averaged away. Prongs are judged by the prong limits, not the band's.
    face_t = ray_thickness(mesh, mesh.triangles_center, mesh.face_normals)
    face_t = np.where(np.isfinite(face_t), face_t, WALL_WARN)

    vt = np.full(len(mesh.vertices), np.inf)
    for corner in range(3):
        np.minimum.at(vt, mesh.faces[:, corner], face_t)
    vt = np.where(np.isfinite(vt), vt, WALL_WARN)

    # anything sticking out past the band is part of the head
    radial = np.linalg.norm(mesh.vertices[:, :2], axis=1)
    is_head = radial > r_out + 0.05
    band_v = ~is_head
    vt[band_v] = np.minimum(vt[band_v], profile_wall_mm(p, mesh.vertices[band_v, 2]))
    lo = np.where(is_head, PRONG_FAIL, WALL_FAIL)
    hi = np.where(is_head, PRONG_WARN, WALL_WARN)
    s = np.clip((vt - lo) / (hi - lo), 0, 1)[:, None]
    rgb = (RED * (1 - s) + GOLD * s).round().astype(np.uint8)
    return rgb, vt


def check(raw_params: dict) -> dict:
    # Bad params come back as a failed issue instead of crashing, so the
    # agent can just pass the message on to the model.
    try:
        built = build_ring(raw_params)
    except (ValueError, TypeError, KeyError) as e:
        return {"passed": False, "params": raw_params, "metrics": {}, "mesh": None,
                "issues": [{"level": "fail", "text": f"Invalid parameters: {e}"}]}

    p, band, ring, L = built["params"], built["band"], built["ring"], built["layout"]
    issues: list[dict] = []

    def add(level, text):
        issues.append({"level": level, "text": text})

    # wall thickness, measured rather than read off the params
    wall = band_wall_stats(band, p)
    w = wall["min_wall_mm"]
    edge_frac = EDGE_WALL_FRACTION[p["profile"]]
    where = (f"at the band's edges, where a {p['profile']} wall is {edge_frac:.0%} of "
             f"band_thickness_mm" if wall["thin_at_edges"] else "across the band")
    if w < WALL_FAIL:
        frac = wall["thin_width_fraction"]
        extent = (f"{frac:.0%} of the band's width is under {WALL_FAIL} mm"
                  if frac >= 0.01 else "the thin metal is a narrow lip right at the edge, "
                                       "which is where casting fills last")
        add("fail", f"Thinnest band wall is {w:.2f} mm {where}. The minimum is {WALL_FAIL} mm, "
                    f"because metal this thin won't fill the mould; {extent}. "
                    f"With this profile, band_thickness_mm must be at least "
                    f"{WALL_FAIL / edge_frac:.2f} mm; or use a profile with thicker edges.")
    elif w < WALL_WARN:
        add("warn", f"Thinnest band wall is {w:.2f} mm {where}. {WALL_WARN} mm or more is "
                    f"recommended for durability (band_thickness_mm >= {WALL_WARN / edge_frac:.2f} "
                    f"with this profile). It can still be cast.")

    # band width
    bw = p["band_width_mm"]
    if bw < WIDTH_FAIL:
        add("fail", f"Band width is {bw:.2f} mm (minimum {WIDTH_FAIL} mm). A band this narrow "
                    f"cuts into the finger and is too weak to hold a head.")

    # prongs
    pd = p["prong_diameter_mm"]
    if pd < PRONG_FAIL:
        add("fail", f"Prong diameter is {pd:.2f} mm (minimum {PRONG_FAIL} mm). Prongs this "
                    f"thin don't cast reliably and can't hold the stone.")
    elif pd < PRONG_WARN:
        add("warn", f"Prong diameter is {pd:.2f} mm; {PRONG_WARN} mm or more is recommended "
                    f"so the prongs survive setting and wear.")

    # does the bottom of the stone clear the finger?
    pav = pavilion_depth_mm(L["stone_d"])
    clr = L["finger_clearance_mm"]
    min_head = pav - p["band_thickness_mm"] + CLEARANCE_WARN
    if clr < 0:
        add("fail", f"The {L['stone_d']:.2f} mm stone's pavilion is {pav:.2f} mm deep and its tip "
                    f"pokes {-clr:.2f} mm into the finger. Raise head_height_mm to at least "
                    f"{min_head:.2f} mm (with this band thickness).")
    elif clr < CLEARANCE_WARN:
        add("warn", f"The stone's tip clears the finger by only {clr:.2f} mm; aim for "
                    f"{CLEARANCE_WARN} mm (head_height_mm >= {min_head:.2f}).")

    # Is the head too heavy for the band? This uses the structural wall, not
    # the edge lip. The lip barely carries any load, and if I used it here,
    # half-round would fail with basically any real stone.
    sw = wall["structural_wall_mm"]
    ratio = L["stone_d"] / (bw * sw) if bw * sw > 0 else float("inf")
    if ratio > HEAD_RATIO_MAX:
        need = L["stone_d"] / HEAD_RATIO_MAX
        add("fail", f"Head is too heavy for the shank: stone diameter / (band width x structural wall) "
                    f"= {L['stone_d']:.2f} / ({bw:.2f} x {sw:.2f}) = {ratio:.2f}, limit {HEAD_RATIO_MAX}. "
                    f"The shank will bend under the stone. Make band width x wall at least "
                    f"{need:.2f} mm^2 (e.g. {bw:.2f} wide needs a {need/bw:.2f} mm structural wall).")

    vol_mm3 = float(abs(ring.volume))
    weight_g = vol_mm3 / 1000.0 * DENSITY_G_CM3[p["metal"]]

    rgb, vt = vertex_colors(ring, p, L["r_out"])

    metrics = {
        "inner_diameter_mm": round(2 * L["r_in"], 3),
        "stone_diameter_mm": round(L["stone_d"], 3),
        "pavilion_depth_mm": round(pav, 3),
        "finger_clearance_mm": round(clr, 3),
        "min_wall_mm": round(w, 3),
        "structural_wall_mm": round(sw, 3),
        "profile_min_wall_mm": round(wall["profile_min_wall_mm"], 3),
        "abs_min_ray_wall_mm": round(wall["abs_min_ray_wall_mm"], 3),
        "median_wall_mm": round(wall["median_wall_mm"], 3),
        "head_ratio": round(ratio, 3),
        "volume_mm3": round(vol_mm3, 2),
        "metal": p["metal"],
        "weight_g": round(weight_g, 2),
        "watertight": bool(ring.is_watertight),
        "boolean_union": built["union_ok"],
        "vertices": int(len(ring.vertices)),
        "faces": int(len(ring.faces)),
        "red_vertex_fraction": round(float(np.mean(vt < WALL_FAIL)), 4),
    }

    passed = not any(i["level"] == "fail" for i in issues)
    mesh_json = {
        "v": ring.vertices.round(4).ravel().tolist(),
        "f": ring.faces.ravel().astype(int).tolist(),
        "c": rgb.ravel().astype(int).tolist(),
    }
    return {"passed": passed, "issues": issues, "metrics": metrics,
            "params": p, "mesh": mesh_json}


if __name__ == "__main__":
    import json
    import sys

    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    r = check(params)
    print(json.dumps({k: r[k] for k in ("passed", "issues", "metrics")}, indent=2))
