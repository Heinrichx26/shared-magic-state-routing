import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
STEP = 35
ORIGIN_X, ORIGIN_Y = 78, 37
CELL = 30
INK, MUTED, BLUE, ORANGE, GREEN = '#223549', '#647687', '#196280', '#A75023', '#327665'
LEFT, RIGHT = '#F0F5F9', '#EDF5F1'


def make_diagram(target):
    document = ET.Element('mxfile', host='app.diagrams.net')
    diagram = ET.SubElement(document, 'diagram', id='routing-layout', name='Shared factory routing')
    graph = ET.SubElement(diagram, 'mxGraphModel', grid='0', page='1', pageWidth='545', pageHeight='331')
    root = ET.SubElement(graph, 'root')
    ET.SubElement(root, 'mxCell', id='0')
    ET.SubElement(root, 'mxCell', id='1', parent='0')

    def box(identifier, value, left, top, width, height, style):
        node = ET.SubElement(root, 'mxCell', id=identifier, value=value, style=style, vertex='1', parent='1')
        ET.SubElement(node, 'mxGeometry', x=str(left), y=str(top), width=str(width), height=str(height), attrib={'as': 'geometry'})

    def center(column, row):
        return ORIGIN_X + column * STEP + CELL / 2, ORIGIN_Y + row * STEP + CELL / 2

    def patch(identifier, column, row, fill, border):
        box(identifier, '', ORIGIN_X + column * STEP, ORIGIN_Y + row * STEP, CELL, CELL,
            f'rounded=1;arcSize=12;fillColor={fill};strokeColor={border};strokeWidth=1;whiteSpace=wrap;html=0;')

    def label(identifier, value, x_pos, y_pos, width, height, size=14, align='center'):
        box(identifier, value, x_pos, y_pos, width, height,
            f'text;html=0;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;'
            f'fontFamily=DejaVu Sans;fontSize={size};fontColor={INK};spacing=0;')

    def path(identifier, points, color):
        node = ET.SubElement(root, 'mxCell', id=identifier, edge='1', parent='1',
                             style=f'edgeStyle=none;rounded=1;arcSize=20;html=0;endArrow=blockThin;'
                                   f'endFill=1;endSize=5;strokeColor={color};strokeWidth=3;')
        geometry = ET.SubElement(node, 'mxGeometry', relative='1', attrib={'as': 'geometry'})
        for role, point in (('sourcePoint', points[0]), ('targetPoint', points[-1])):
            ET.SubElement(geometry, 'mxPoint', x=str(point[0]), y=str(point[1]), attrib={'as': role})
        remainder = ET.SubElement(geometry, 'Array', attrib={'as': 'points'})
        for x_pos, y_pos in points[1:-1]:
            ET.SubElement(remainder, 'mxPoint', x=str(x_pos), y=str(y_pos))

    for row in range(7):
        for column in range(11):
            if column == 5 and row != 1:
                continue
            fill = LEFT if column < 5 else RIGHT
            border = '#D2DFE7' if column < 5 else '#D2E3DC'
            if column == 5:
                fill, border = '#FCE5D7', ORANGE
            patch(f'tile-{column}-{row}', column, row, fill, border)

    paths = [[(0, 4), (2, 4), (2, 6)], [(0, 1), (6, 1), (6, 6)], [(10, 1), (8, 1), (8, 6)]]
    for index, route in enumerate(paths):
        points = [center(column, row) for column, row in route]
        finish_x, finish_y = points[-1]
        points[-1] = finish_x, finish_y - 8
        path(f'route-{index}', points, BLUE if index < 2 else GREEN)

    factories = [(0, row) for row in range(6)] + [(10, 0), (10, 1)]
    ready = {(0, 1), (0, 4), (10, 1)}
    for index, (column, row) in enumerate(factories):
        x_pos, y_pos = center(column, row)
        fill = INK if (column, row) in ready else '#FFFFFF'
        box(f'factory-{index}', '', x_pos - 6, y_pos - 6, 12, 12,
            f'ellipse;aspect=fixed;fillColor={fill};strokeColor={INK};strokeWidth=1.2;html=0;')

    for index, column in enumerate((1, 2, 3, 4, 6, 7, 8, 9)):
        x_pos, y_pos = center(column, 6)
        fill = INK if column in (2, 6, 8) else '#FFFFFF'
        box(f'port-{index}', '', x_pos - 5, y_pos - 5, 10, 10,
            f'rounded=0;fillColor={fill};strokeColor={INK};strokeWidth=1.2;html=0;')

    label('left-bank', 'Left bank', 78, 8, 170, 23, 16)
    label('right-bank', 'Right bank', 288, 8, 170, 23, 16)
    label('crossing-label', 'Crossing', 234, 16, 70, 18, 13)
    box('callout', '', 267.5, 36, 1, 29, f'fillColor={ORANGE};strokeColor=none;html=0;')
    legend = [(97, 'Factory output', 'ellipse', INK), (251, 'Program port', 'rounded=0', INK),
              (394, 'Routing tile', 'rounded=1;arcSize=12', '#D2DFE7')]
    for index, (x_pos, title, shape, stroke) in enumerate(legend):
        fill = LEFT if index == 2 else 'white'
        box(f'legend-symbol-{index}', '', x_pos, 291, 11, 11,
            f'{shape};fillColor={fill};strokeColor={stroke};strokeWidth=1.2;html=0;')
        label(f'legend-text-{index}', title, x_pos + 18, 285, 112, 23, 13, 'left')

    ET.indent(document)
    ET.ElementTree(document).write(target, encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser()
    default_drawio = Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'draw.io' / 'draw.io.exe'
    default_inkscape = Path(os.environ.get('ProgramFiles', '')) / 'Inkscape' / 'bin' / 'inkscape.com'
    parser.add_argument('--drawio', default=str(default_drawio) if default_drawio.is_file() else 'drawio')
    parser.add_argument('--inkscape', default=str(default_inkscape) if default_inkscape.is_file() else 'inkscape')
    parser.add_argument('--output', type=Path, default=ROOT / 'article' / 'figures')
    options = parser.parse_args()
    options.output.mkdir(exist_ok=True, parents=True)
    target = options.output.resolve() / 'layout'
    make_diagram(target.with_suffix('.drawio'))
    subprocess.run([options.drawio, '--export', '--format', 'svg', '--border', '12', '--output',
                    str(target.with_suffix('.svg')), str(target.with_suffix('.drawio'))],
                   check=True, timeout=35, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if not target.with_suffix('.svg').exists():
        raise RuntimeError('The diagrams.net export did not produce an SVG.')
    svg_path = target.with_suffix('.svg')
    svg_tree = ET.parse(svg_path)
    svg_root = svg_tree.getroot()
    for node in svg_root.iter():
        style = node.get('style')
        if style:
            cleaned = ';'.join(rule for rule in style.split(';')
                               if rule.strip() and not rule.strip().startswith(
                                   ('color-scheme:', 'background-color:', 'background:')))
            if cleaned:
                node.set('style', cleaned)
            else:
                node.attrib.pop('style')
    svg_tree.write(svg_path, encoding='utf-8', xml_declaration=True)
    subprocess.run([options.inkscape, 'layout.svg', '--export-type=pdf', '--export-text-to-path',
                    '--export-filename=layout.pdf'], cwd=target.parent, check=True, timeout=30)
    overlay = target.parent / 'layout.pdf_tex'
    if overlay.exists():
        overlay.unlink()


if __name__ == '__main__':
    main()
