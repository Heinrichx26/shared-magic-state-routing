"""Redistribute the six_port legend items evenly over the full figure height."""
from pathlib import Path
import re

svg_path = Path(__file__).resolve().parents[1] / 'article' / 'figures' / 'six_port.svg'
svg = svg_path.read_text(encoding='utf-8')

# The four legend rows have label-rect y values 27, 61, 95, 129  (height=22)
# and marker-rect y values                      31, 65, 99, 133  (height=13)
# Figure height is 190 px.  Distribute evenly: tops at 16, 59, 102, 145.
old_label_ys  = [27,  61,  95,  129]
new_label_ys  = [16,  59, 102,  145]
old_marker_ys = [31,  65,  99,  133]
new_marker_ys = [20,  63, 106,  149]

for old, new in zip(old_label_ys, new_label_ys):
    pat  = f'y="{old}" height="22"'
    repl = f'y="{new}" height="22"'
    count = svg.count(pat)
    print(f'label y={old}: {count} match(es) -> {new}')
    svg = svg.replace(pat, repl)

for old, new in zip(old_marker_ys, new_marker_ys):
    pat  = f'y="{old}" height="13"'
    repl = f'y="{new}" height="13"'
    count = svg.count(pat)
    print(f'marker y={old}: {count} match(es) -> {new}')
    svg = svg.replace(pat, repl)

svg_path.write_text(svg, encoding='utf-8')
print('Done.')
