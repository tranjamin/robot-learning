"""Collision solids exported directly from the Three.js Vienna scene.

Axis mapping: Three (x,y,z) -> MuJoCo (x,-z,y). Box dimensions are full
extents in the export; MuJoCo sizes are half extents. Landmark parts use
separate convex hulls, so the whole city is never one obstructing hull.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

TRACKS = Path(__file__).parent / 'tracks'


_FACADE_PALETTE = (
    "0.93 0.88 0.77 1",  # Viennese cream
    "0.90 0.80 0.60 1",  # Schönbrunn ochre yellow
    "0.89 0.79 0.73 1",  # Baroque pale rose
    "0.84 0.86 0.80 1",  # Soft sage plaster
)


def _vienna_rgba(name: str, idx: int) -> str:
    """Return authentic Viennese RGBA colors for MuJoCo rendering (visual only; zero physics impact)."""
    if "track-terrain" in name:
        return "0.21 0.22 0.25 1"  # Dark asphalt road
    if "road-bump" in name:
        return "0.95 0.68 0.12 1"  # Saffron gold washboard bumps
    if "painted-kerb" in name:
        return "0.85 0.16 0.16 1" if (idx % 2 == 0) else "0.96 0.96 0.96 1"
    if "infield-garden" in name:
        return "0.22 0.50 0.22 1"  # Park grass
    if "garden-border" in name:
        return "0.80 0.74 0.64 1"
    if "tree-crown" in name:
        return "0.16 0.44 0.18 1"
    if "planter" in name:
        return "0.60 0.42 0.30 1"
    if "church-dome" in name:
        return "0.24 0.58 0.50 1"  # Oxidized copper dome
    if "cathedral-roof" in name:
        return "0.20 0.30 0.36 1"  # Dark slate roof
    if "roof" in name:
        return "0.68 0.26 0.18 1"  # Terracotta tile roofs
    if "start-crossbar" in name:
        return "0.86 0.16 0.16 1"  # Red start/finish banner
    if "start-post" in name or "flagpole" in name:
        return "0.94 0.94 0.95 1"
    if "facade" in name or "dormer" in name or "portico" in name:
        return _FACADE_PALETTE[idx % len(_FACADE_PALETTE)]
    if any(k in name for k in ("church-base", "limestone", "plinth", "cornice", "tower", "corner")):
        return "0.84 0.80 0.72 1"  # Warm limestone
    if "bench" in name:
        return "0.48 0.30 0.16 1"  # Warm wood
    return "0.30 0.31 0.34 1"      # Wrought iron / stone details


def inject_city(root):
    body = root.find("worldbody/body[@name='course']")
    asset = root.find('asset')
    for idx, g in enumerate(json.loads((TRACKS/'vienna-collisions.json').read_text())['geoms']):
        attrs = dict(
            name=g['name'],
            contype='1',
            conaffinity='1',
            friction='0.8 0.005 0.0001',
            rgba=_vienna_rgba(g['name'], idx),
        )
        if g['kind']=='box':
            x,y,z=g['position'];w,h,d=g['size']
            attrs.update(type='box',pos=f'{x} {-z} {y}',size=f'{w/2} {d/2} {h/2}')
            if 'quaternion' in g:
                q=g['quaternion'];attrs['quat']=f'{q[3]} {q[0]} {-q[2]} {q[1]}'
            else:attrs['euler']=f"0 0 {g['yaw']}"
        else:
            v=g['vertices'];vertices=[]
            for i in range(0,len(v),3):vertices.extend([v[i],-v[i+2],v[i+1]])
            ET.SubElement(asset,'mesh',name=g['name'],vertex=' '.join(map(str,vertices)))
            attrs.update(type='mesh',mesh=g['name'])
        ET.SubElement(body,'geom',attrs)
    _inject_lane_lines(body)


def _inject_lane_lines(body):
    """Add purely visual white lane divider lines (contype=0, conaffinity=0) along the 4-lane Vienna circuit."""
    import math
    import numpy as np
    from .vienna_terrain import POINTS, MITERS, height_at

    # 3 interior lane boundaries separating the 4 lanes (-0.78, -0.26, +0.26, +0.78 m)
    lane_offsets = (-0.52, 0.0, 0.52)
    n_pts = len(POINTS)
    for l_idx, lat in enumerate(lane_offsets):
        for i in range(n_pts):
            j = (i + 1) % n_pts
            p0 = POINTS[i] + MITERS[i] * lat
            p1 = POINTS[j] + MITERS[j] * lat
            # Subdivide segment 3 (washboard valleys) so lines hug the recessed valleys too
            n_sub = 12 if i == 3 else 4
            for s in range(n_sub):
                t0, t1 = s / n_sub, (s + 1) / n_sub
                a = p0 + t0 * (p1 - p0)
                b = p0 + t1 * (p1 - p0)
                mid = 0.5 * (a + b)
                za = height_at(float(a[0]), float(a[1]))
                zb = height_at(float(b[0]), float(b[1]))
                zm = 0.5 * (za + zb) + 0.0025
                dx, dy, dz = float(b[0] - a[0]), float(b[1] - a[1]), float(zb - za)
                seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                if seg_len < 1e-4:
                    continue
                yaw = math.atan2(dy, dx)
                pitch = -math.atan2(dz, math.hypot(dx, dy))
                ET.SubElement(
                    body,
                    "geom",
                    name=f"lane_line_{l_idx}_{i}_{s}",
                    type="box",
                    pos=f"{mid[0]:.4f} {mid[1]:.4f} {zm:.4f}",
                    size=f"{seg_len / 2.0:.4f} 0.012 0.0015",
                    euler=f"0 {pitch:.5f} {yaw:.5f}",
                    contype="0",
                    conaffinity="0",
                    rgba="0.96 0.96 0.96 0.95",
                )


def scale_terrain(root,scale):
    from .vienna_terrain import BASE
    for mesh in root.findall('asset/mesh'):
        if not mesh.get('name','').startswith('terrain_'):continue
        import numpy as np
        v=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)
        v[:,2]=BASE+scale*(v[:,2]-BASE)
        mesh.set('vertex',' '.join(map(str,v.ravel())))
    for geom in root.findall('worldbody/body/geom'):
        if 'painted-kerb' not in geom.get('name',''):continue
        p=list(map(float,geom.get('pos').split()))
        p[2]+=(scale-1)*(p[2]-.0075-BASE)
        geom.set('pos',' '.join(map(str,p)))
