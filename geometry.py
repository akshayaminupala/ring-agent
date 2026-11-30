"""Turns ring parameters into a 3D mesh, in mm.

The finger goes along Z and the stone sits on top, pointing +Y.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh
from trimesh.creation import cylinder, revolve, torus

PROFILES = ("flat", "comfort", "half_round")
METALS = ("14k_yellow", "18k_yellow", "18k_white", "platinum", "silver")

# used when the model leaves something out
DEFAULTS = {
    "us_size": 6,
    "band_width_mm": 2.0,
    "band_thickness_mm": 1.6,
    "profile": "comfort",
    "stone_ct": 1.0,
    "prong_count": 4,
    "prong_diameter_mm": 0.9,
    "head_height_mm": 4.5,
    "metal": "14k_yellow",
}

# how thick the band is at its edges, as a fraction of the full thickness
EDGE_WALL_FRACTION = {"flat": 1.0, "comfort": 0.65, "half_round": 0.25}

PROFILE_POINTS = 48
SECTIONS = 128


def inner_diameter_mm(us_size: float) -> float:
    return 11.63 + 0.8128 * us_size


def stone_diameter_mm(carats: float) -> float:
    # weight goes with volume (d^3), so diameter goes with the cube root
    return 6.5 * carats ** (1.0 / 3.0)


def pavilion_depth_mm(stone_d: float) -> float:
    # the pointy part under the stone is roughly 43% of its width
    return 0.43 * stone_d


def normalize_params(raw: dict) -> dict:
    # Fill in defaults and clean up spellings like "18k white".
    # Only raises for things I literally can't build. "Builds but won't cast"
    # is the checker's call, not this function's.
    p = dict(DEFAULTS)
    p.update({k: v for k, v in (raw or {}).items() if v is not None})

    def norm(s):
        return str(s).strip().lower().replace(" ", "_").replace("-", "_")

    p["profile"] = norm(p["profile"])
    p["metal"] = norm(p["metal"])
    for k in ("us_size", "band_width_mm", "band_thickness_mm", "stone_ct",
              "prong_diameter_mm", "head_height_mm"):
        p[k] = float(p[k])
    p["prong_count"] = int(p["prong_count"])

    errors = []
    if not 3 <= p["us_size"] <= 13:
        errors.append(f"us_size must be 3-13 (got {p['us_size']})")
    if p["profile"] not in PROFILES:
        errors.append(f"profile must be one of {PROFILES} (got {p['profile']!r})")
    if p["metal"] not in METALS:
        errors.append(f"metal must be one of {METALS} (got {p['metal']!r})")
    if p["prong_count"] not in (4, 6):
        errors.append(f"prong_count must be 4 or 6 (got {p['prong_count']})")
    for k in ("band_width_mm", "band_thickness_mm", "stone_ct",
              "prong_diameter_mm", "head_height_mm"):
        if p[k] <= 0:
            errors.append(f"{k} must be positive (got {p[k]})")
    if errors:
        raise ValueError("; ".join(errors))
    return p


def profile_radii(r_in: float, width: float, thick: float, profile: str,
                  z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Inner and outer radius at each point across the band's width.
    #   flat: plain rectangle
    #   comfort: inside bulges toward the finger, so the edges are thinner
    #   half_round: outside is a dome, edges end in a thin lip
    h = width / 2.0
    u = np.clip(np.asarray(z, dtype=float) / h, -1, 1)

    if profile == "flat":
        inner = np.full_like(u, r_in)
        outer = np.full_like(u, r_in + thick)
    elif profile == "comfort":
        dome = (1 - EDGE_WALL_FRACTION["comfort"]) * thick
        inner = r_in + dome * u ** 2
        outer = np.full_like(u, r_in + thick)
    elif profile == "half_round":
        edge = EDGE_WALL_FRACTION["half_round"] * thick
        inner = np.full_like(u, r_in)
        outer = r_in + edge + (thick - edge) * np.sqrt(np.clip(1 - u ** 2, 0, 1))
    else:
        raise ValueError(f"unknown profile {profile!r}")
    return inner, outer


def profile_wall_mm(p: dict, z: np.ndarray) -> np.ndarray:
    # The exact wall thickness, straight from the shape. The checker uses this
    # for thin edges that random ray samples are too coarse to catch.
    inner, outer = profile_radii(0.0, p["band_width_mm"], p["band_thickness_mm"],
                                 p["profile"], z)
    return outer - inner


def profile_area_mm2(p: dict) -> float:
    # Area of the band's cross-section, i.e. how much metal holds up the head.
    # For a flat band it's just width x thickness, and it only ever goes up
    # when the band gets wider or thicker.
    h = p["band_width_mm"] / 2.0
    z = np.linspace(-h, h, 2001)
    return float(np.trapezoid(profile_wall_mm(p, z), z))


def band_cross_section(r_in: float, width: float, thick: float, profile: str) -> np.ndarray:
    h = width / 2.0
    z = np.linspace(-h, h, PROFILE_POINTS)
    inner, outer = profile_radii(r_in, width, thick, profile, z)

    # up the outside, back down the inside: counter-clockwise, so the
    # normals face out once it's revolved
    outer_pts = np.column_stack([outer, z])
    inner_pts = np.column_stack([inner, z])[::-1]
    loop = np.vstack([outer_pts, inner_pts])
    return np.vstack([loop, loop[:1]])


def build_band(p: dict) -> trimesh.Trimesh:
    # spin the 2D cross-section all the way around the finger
    r_in = inner_diameter_mm(p["us_size"]) / 2.0
    xs = band_cross_section(r_in, p["band_width_mm"], p["band_thickness_mm"], p["profile"])
    band = revolve(xs, sections=SECTIONS)
    if band.volume < 0:
        band.invert()
    return band


def head_layout(p: dict) -> dict:
    # heights along +Y that the checker needs too
    r_in = inner_diameter_mm(p["us_size"]) / 2.0
    r_out = r_in + p["band_thickness_mm"]
    stone_d = stone_diameter_mm(p["stone_ct"])
    girdle_y = r_out + p["head_height_mm"]
    culet_y = girdle_y - pavilion_depth_mm(stone_d)
    return {
        "r_in": r_in,
        "r_out": r_out,
        "stone_d": stone_d,
        "girdle_y": girdle_y,
        "culet_y": culet_y,
        "finger_clearance_mm": culet_y - r_in,  # gap between the stone's tip and the skin
    }


def build_head(p: dict) -> list[trimesh.Trimesh]:
    L = head_layout(p)
    stone_r = L["stone_d"] / 2.0
    pr = p["prong_diameter_mm"] / 2.0
    n = p["prong_count"]

    # The stone is wider than the band, so the prongs lean out like a basket:
    # feet on the band, tips just past the edge of the stone.
    base_r = min(stone_r * 0.45, max(p["band_width_mm"] / 2.0 - pr, 0.3))
    tip_r = stone_r + pr * 0.3
    base_y = L["r_out"] - 0.3  # dip into the band a bit so they actually join
    tip_y = L["girdle_y"] + max(0.6, 0.12 * L["stone_d"])  # enough to fold over the stone

    parts = []
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n  # half-step offset, like real settings
        ca, sa = math.cos(a), math.sin(a)
        p0 = [base_r * ca, base_y, base_r * sa]
        p1 = [tip_r * ca, tip_y, tip_r * sa]
        parts.append(cylinder(radius=pr, segment=[p0, p1], sections=16))

    # ring of metal under the stone that ties the prongs together
    rail_y = L["girdle_y"] - 0.35 * pavilion_depth_mm(L["stone_d"])
    t = (rail_y - base_y) / (tip_y - base_y)
    rail_r = base_r + (tip_r - base_r) * t
    rail = torus(major_radius=rail_r, minor_radius=pr, major_sections=48, minor_sections=12)
    rail.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    rail.apply_translation([0, rail_y, 0])
    parts.append(rail)
    return parts


def build_ring(raw_params: dict) -> dict:
    p = normalize_params(raw_params)
    band = build_band(p)
    head_parts = build_head(p)
    head = trimesh.util.concatenate(head_parts)
    # Proper union so overlaps aren't counted twice in the weight.
    # If that fails for some reason, just stack the pieces.
    try:
        ring = trimesh.boolean.union([band, *head_parts])
        union_ok = True
    except Exception:
        ring = trimesh.util.concatenate([band, head])
        union_ok = False
    return {"params": p, "band": band, "head": head, "ring": ring,
            "layout": head_layout(p), "union_ok": union_ok}
