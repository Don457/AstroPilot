"""Dependency-free, offline SVG and observation log."""
import numpy as np


def render(out, result, phase, rv, orbit):
    teal, gold, light = "#54e2ca", "#ffbd73", "#acbed1"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 480" width="1000" height="480">',
             '<rect width="1000" height="480" rx="16" fill="#101e30"/>']

    def label(x, y, s, size=14, color=light):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}">{s}</text>')

    def curve(x, y, color, points=False):
        coords = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
        if points:
            parts.extend(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}"/>' for a,b in zip(x,y))
        else:
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{coords}"/>')

    label(38, 44, "AstroPilot", 28, "white")
    label(701, 41, "ARCHIVE REPLAY   /   v0.1", 16, teal)
    label(38, 92, "01    KEPLER    /    KIC 10666592", 15, teal)
    label(526, 92, "02    GAIA BH1    /    FEROS", 15, gold)
    label(38, 131, f"Box period   {result['transit']['period_days']:.3f} d", 24, "white")
    adaptive = result["policies"]["adaptive"]
    label(526, 131, f"RV orbit   {adaptive['params'][0]:.2f} d", 24, "white")
    for x, ticks in [(90, ["0", "-4k", "-8k"]), (580, ["150", "75", "0"])]:
        for y, tick in zip([177, 257, 337], ticks):
            label(x-38, y+5, tick)
            curve([x,x+376], [y,y], "#263a50")
    p, f = phase
    bins = np.linspace(-.15,.15,101)
    med = [np.median(f[(p>=a)&(p<b)]) for a,b in zip(bins,bins[1:])]
    curve(np.linspace(92,464,100), 177-np.array(med)/50, teal)
    label(90, 362, "-0.15                     0                     +0.15")
    label(90, 389, "Orbital phase   /   flux change (ppm)")
    t = np.linspace(rv[0,0], rv[-1,0], 240)
    def xcoord(t):
        return 580+376*(t-rv[0,0])/np.ptp(rv[:,0])
    curve(xcoord(t), 337-orbit(t,adaptive["params"])*160/150, gold)
    curve(xcoord(rv[:35,0]),337-rv[:35,1]*160/150,light,True)
    for a in adaptive["actions"]:
        curve([xcoord(a["hjd"])],[337-a["observed"]*160/150],teal,True)
    curve(xcoord(rv[-3:,0]),337-rv[-3:,1]*160/150,"#ff89b2",True)
    label(580,362, f"{t[0]:.0f}                                                    {t[-1]:.0f}")
    label(580,389,"HJD   /   radial velocity (km/s)")
    label(38,442,"Phase bins show median flux",15)
    label(526,442,"Training",15)
    label(650,442,"Selected visits",15,teal)
    label(836,442,"Held out",15,"#ff89b2")
    parts.append("</svg>")
    svg = "\n".join(parts)
    (out/"preview.svg").write_text(svg, encoding="utf8")
    rows = []
    for name, policy in result["policies"].items():
        rows.append(f"<h2>{name} · holdout RMSE {policy['test_rmse_kms']:.3f} km/s</h2>")
        for i,a in enumerate(policy["actions"],1):
            options = "".join(f"<li>{t:.5f} · {s:.4f} km/s</li>" for t,s in zip(a["options_hjd"],a["options_sigma"]))
            rows.append(f"""<details><summary>Visit {i} · HJD {a['hjd']:.5f} · predicted {a['predicted']:.3f} → observed {a['observed']:.3f} km/s</summary>
            Model uncertainty before selection, in time order<ul>{options}</ul>
            Updated period {a['period_after_days']:.4f} d</details>""")
    html = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>AstroPilot · Archive replay</title><style>body{max-width:1000px;margin:3% auto;padding:0 1rem;font:16px/1.6 system-ui;color:#162940}
    svg{width:100%;height:auto}details{padding:12px;background:#eef4f9;margin:6px 0}summary{cursor:pointer}h2{font-size:20px}</style>"""
    (out/"index.html").write_text(html+svg+"<p>Archived measurements. Equal-cost visits. Three held-out dates on one binary. Expand a visit to inspect its alternatives.</p>"+"".join(rows),encoding="utf8")
