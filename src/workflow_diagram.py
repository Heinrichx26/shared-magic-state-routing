"""Export the certification workflow through diagrams.net and Inkscape."""

import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ('records', 'Bank records', 'pattern histograms\nwithin each bank', '#EDF2F4', '#34475B'),
    ('rank', 'Routing rank', 'disjoint paths\nfor every ready set', '#EDF2F4', '#34475B'),
    ('bound', 'Information bound', 'joint records raise\nservice by \u2264 b times', '#E3F0EE', '#08746B'),
    ('exact', 'Exact capacity', '\u2264 81 couplings\n\u2264 81(n+1) cuts', '#E3F0EE', '#08746B'),
    ('certify', 'Certified choice', 'dual values give\na lower bound', '#F6E0CF', '#8C4A29'),
]


def draw(target):
    document = ET.Element('mxfile', host='app.diagrams.net')
    page = ET.SubElement(document, 'diagram', id='workflow', name='Certification workflow')
    graph = ET.SubElement(page, 'mxGraphModel', grid='0', page='0')
    parent = ET.SubElement(graph, 'root')
    ET.SubElement(parent, 'mxCell', id='0')
    ET.SubElement(parent, 'mxCell', id='1', parent='0')

    def cell(identity, text, left, top, width, height, style):
        item = ET.SubElement(parent, 'mxCell', id=identity, parent='1', vertex='1', value=text, style=style+';html=0;')
        ET.SubElement(item, 'mxGeometry', x=str(left), y=str(top), width=str(width), height=str(height), attrib={'as': 'geometry'})

    width, gap = 118, 26
    for index, (identity, title, body, fill, edge) in enumerate(STAGES):
        left = index*(width+gap)
        cell(identity, '', left, 0, width, 74,
             f'rounded=1;arcSize=10;fillColor={fill};strokeColor={edge};strokeWidth=1.1')
        cell(identity+'-title', title, left, 6, width, 20,
             f'text;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize=12;fontStyle=1;fontColor={edge};align=center')
        cell(identity+'-body', body, left+4, 28, width-8, 40,
             'text;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize=10.5;fontColor=#273F4B;align=center;whiteSpace=wrap')
        if index:
            arrow = ET.SubElement(parent, 'mxCell', id=f'arrow-{index}', parent='1', edge='1', source=STAGES[index-1][0],
                                  target=identity, style='endArrow=block;endSize=5;strokeColor=#6B7C88;strokeWidth=1.2;html=0;')
            ET.SubElement(arrow, 'mxGeometry', relative='1', attrib={'as': 'geometry'})
    span = len(STAGES)*width+(len(STAGES)-1)*gap
    cell('replay', '', 0, 96, span, 30, 'rounded=1;arcSize=20;fillColor=#FFFFFF;strokeColor=#B6C1C8;dashed=1;strokeWidth=1')
    cell('replay-text', 'Replay: queues, compiled schedules, cultivation traces and protocol acceptance streams',
         0, 96, span, 30, 'text;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize=10.5;fontColor=#34475B;align=center')
    ET.ElementTree(document).write(target, encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drawio', default=str(Path(os.environ.get('LOCALAPPDATA', ''))/'Programs/draw.io/draw.io.exe'))
    parser.add_argument('--inkscape', default=str(Path(os.environ.get('ProgramFiles', ''))/'Inkscape/bin/inkscape.com'))
    args = parser.parse_args()
    folder = ROOT/'article/figures'
    draw(folder/'workflow.drawio')
    options = dict(cwd=folder, check=True, timeout=55, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    subprocess.run([args.drawio, '--export', '--format', 'svg', '--border', '3', '--output', str(folder/'workflow.svg'),
                    str(folder/'workflow.drawio')], **options)
    subprocess.run([args.inkscape, 'workflow.svg', '--export-type=pdf', '--export-filename=workflow.pdf'], **options)
    subprocess.run([args.inkscape, 'workflow.svg', '--export-type=pdf', '--export-latex',
                    '--export-filename=workflow_overlay.pdf'], **options)


if __name__ == '__main__':
    main()
