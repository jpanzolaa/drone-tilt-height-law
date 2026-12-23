"""Imprime la tabla de los escenarios de Webots (logs/scn_*.json)."""
import glob, json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
print(f"{'escenario':14s} vis_all worst max_h max_v  dev   d_range     dz_range     tilt  sep  wall")
for f in sorted(glob.glob(os.path.join(R, "scn_*.json"))):
    q = json.load(open(f))
    print(f"{q['name']:14s} {q['vis_all']:6.1f} {q['vis_worst']:6.1f} {q['max_h']:5.1f} {q['max_v']:5.1f} {q['mean_dev']:5.2f}  {q['d_range'][0]:4.2f}-{q['d_range'][1]:4.2f}  {q['dz_range'][0]:5.2f}-{q['dz_range'][1]:4.2f}  {q['max_tilt']:5.1f} {q['min_sep']:5.2f} ", "" if q['min_wall'] is None else f"{q['min_wall']:.2f}")
