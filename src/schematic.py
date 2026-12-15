"""Render the editable diagrams.net switch drawing and its Inkscape text overlay."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as xml


PLOTS = Path(__file__).resolve().parents[1] / 'article' / 'figures'
INK, BLUE, COPPER, GREY = '#1B3045', '#16598B', '#B3481E', '#91A3B0'


def create():
    document = xml.Element('mxfile', host='app.diagrams.net')
    sheet = xml.SubElement(document, 'diagram', name='One-slot retention', id='switch')
    model = xml.SubElement(sheet, 'mxGraphModel', page='0', grid='1', background='#ffffff')
    root = xml.SubElement(model, 'root')
    xml.SubElement(root, 'mxCell', id='0')
    xml.SubElement(root, 'mxCell', id='1', parent='0')

    def shape(name, kind, horizontal, vertical, width, height, fill, edge, thickness, label=''):
        style = (f'shape={kind};html=0;fillColor={fill};strokeColor={edge};strokeWidth={thickness};'
                 f'fontColor={INK};fontFamily=Arial;fontSize=22;align=center;verticalAlign=middle;')
        cell = xml.SubElement(root, 'mxCell', id=name, parent='1', vertex='1', value=label, style=style)
        xml.SubElement(cell, 'mxGeometry', {'x':str(horizontal-width/2), 'y':str(vertical-height/2),
                                          'width':str(width), 'height':str(height), 'as':'geometry'})

    def stroke(name, start, stop, tint, thickness, detail=''):
        style = (f'edgeStyle=none;html=0;strokeColor={tint};strokeWidth={thickness};'
                 'startArrow=none;endArrow=none;' + detail)
        cell = xml.SubElement(root, 'mxCell', id=name, edge='1', parent='1', style=style)
        geometry = xml.SubElement(cell, 'mxGeometry', {'relative':'1', 'as':'geometry'})
        for point, role in ((start,'sourcePoint'), (stop,'targetPoint')):
            xml.SubElement(geometry, 'mxPoint', {'x':str(point[0]), 'y':str(point[1]), 'as':role})

    def pair(name, start, stop):
        stroke(name+'-link', start, stop, COPPER, 3.5)
        for suffix, point in (('hub', start), ('port', stop)):
            shape(name+'-'+suffix, 'ellipse', *point, 15, 15, COPPER, '#ffffff', 1.4)

    shape('canvas', 'rectangle', 320, 147, 640, 294, '#ffffff', 'none', 0)
    stroke('column-time', (306, 18), (479, 18), '#62798A', 2.4, 'endArrow=block;endFill=1;endSize=5;')
    stroke('row-divider', (5, 148), (635, 148), '#CFDCE3', 1.6)
    for name, title, center, level, width in [('first','Slot 1',257,18,84), ('second','Slot 2',536,18,84),
                                              ('inject','Injection',74,88,140), ('gate','Remote gate',74,220,148)]:
        shape(name,'text',center,level,width,32,'none','none',0,title)
    for column, center in enumerate((257,536)):
        hub, port = center - 72, center + 72
        for row, level in enumerate((88,220)):
            key = f'slot{column+1}-row{row+1}'
            offsets = (-39,39) if row else (0,)
            if column == 0:
                stroke(key+'-waiting', (hub,level), (port,level+offsets[-1]), GREY, 2.5,
                       'dashed=1;dashPattern=3 3;')
            shape(key+'-hub', 'rectangle', hub,level,65,65,'#F2F6F9',INK,2.55)
            for offset in offsets:
                shape(key+f'-module{offset}', 'ellipse', port,level+offset,47,47,'#FFFFFF',INK,2.55)
            if row == 0:
                shape(key+'-state', 'rhombus',hub-10,level,26,29,BLUE,'#ffffff',1.1)
                if column:
                    pair(key+'-injection', (hub+15,level), (port,level))
            else:
                pair(key+'-retained', (hub+9,level-13), (port,level-39))
                if column:
                    pair(key+'-incoming', (hub+9,level+13), (port,level+39))
    xml.indent(document)
    xml.ElementTree(document).write(PLOTS / 'switch.drawio', encoding='utf-8', xml_declaration=True)


def render():
    drawio = os.environ.get('DRAWIO') or shutil.which('drawio') or shutil.which('draw.io')
    if not drawio:
        drawio = Path(os.environ['LOCALAPPDATA']) / 'Programs/draw.io/draw.io.exe'
    inkscape = os.environ.get('INKSCAPE') or shutil.which('inkscape.com') or shutil.which('inkscape')
    if not inkscape:
        inkscape = Path(os.environ['ProgramFiles']) / 'Inkscape/bin/inkscape.com'
    hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    subprocess.run([drawio, '--export', '--format', 'svg', '--border', '0', '--output', 'switch.svg',
                    'switch.drawio'], cwd=PLOTS, check=True, timeout=60, creationflags=hidden)
    drawing = xml.parse(PLOTS / 'switch.drawio')
    tree = xml.parse(PLOTS / 'switch.svg')
    base = tree.getroot()
    namespace = '{http://www.w3.org/2000/svg}'
    xml.register_namespace('', namespace[1:-1])
    xml.register_namespace('xlink','http://www.w3.org/1999/xlink')
    base.attrib.pop('style', None)
    for parent in list(base.iter()):
        for child in list(parent):
            if child.tag in (namespace+'switch', namespace+'foreignObject', namespace+'text'):
                parent.remove(child)
    labels = xml.SubElement(base, namespace+'g', id='labels')
    for vertex in drawing.findall('.//mxCell[@vertex="1"]'):
        if not vertex.get('value'):
            continue
        box = vertex.find('mxGeometry')
        horizontal = float(box.get('x')) + float(box.get('width')) / 2
        vertical = float(box.get('y')) + float(box.get('height')) / 2 + 7.5
        tag = xml.SubElement(labels, namespace+'text', x=str(horizontal), y=str(vertical),
                             style=f'font-family:Arial;font-size:22px;text-anchor:middle;fill:{INK}')
        tag.text = vertex.get('value')
    tree.write(PLOTS / 'switch.svg', encoding='utf-8', xml_declaration=True)
    subprocess.run([inkscape, 'switch.svg', '--export-type=pdf', '--export-latex', '--export-filename=switch.pdf'],
                   cwd=PLOTS, check=True, timeout=60, creationflags=hidden)
    overlay = (PLOTS / 'switch.pdf_tex').read_text(encoding='utf-8')
    assert all(label in overlay for label in ('Injection', 'Remote gate','Slot 1','Slot 2'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initialize', action='store_true', help='Recreate the diagrams.net source before export')
    if parser.parse_args().initialize:
        create()
    render()
