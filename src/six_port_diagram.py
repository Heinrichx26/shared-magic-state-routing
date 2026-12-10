"""Export the six-port floorplan through diagrams.net and Inkscape."""

import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]


def draw(target):
    document = ET.Element('mxfile', host='app.diagrams.net')
    page = ET.SubElement(document, 'diagram', id='six-port', name='Factory sites')
    graph = ET.SubElement(page, 'mxGraphModel', grid='0', page='0')
    parent = ET.SubElement(graph, 'root')
    ET.SubElement(parent, 'mxCell', id='0')
    ET.SubElement(parent, 'mxCell', id='1', parent='0')

    def shape(identity, text, left, top, width, height, style):
        cell = ET.SubElement(parent, 'mxCell', id=identity, parent='1', vertex='1', value=text, style=style+';html=0;')
        ET.SubElement(cell, 'mxGeometry', x=str(left), y=str(top), width=str(width), height=str(height), attrib={'as':'geometry'})

    for row in range(7):
        for column in range(9):
            if column == 4 and row != 1:
                continue
            fill, edge = ('#F6E0CF', '#A35A31') if column == 4 else ('#EDF2F4','#C2CFD5')
            shape(f'tile-{column}-{row}', '', 26+column*26, row*26, 23, 23,
                  f'rounded=0;fillColor={fill};strokeColor={edge};strokeWidth=0.7')
    sites = [(0, row) for row in range(4)] + [(8, row) for row in range(2)]
    for index, (column,row) in enumerate(sites,1):
        shade = '#287A72' if index <= 3 else '#415670'
        shape(f'output-{index}', str(index), 27+26*column, 1+26*row, 21, 21,
              f'ellipse;fillColor={shade};strokeColor=none;fontColor=#FFFFFF;fontFamily=Arial;fontSize=12')
    for column in (1,2,3,5,6,7):
        shape(f'port-{column}', '',32+column*26,162,11,11,'rounded=0;fillColor=#273F4B;strokeColor=none')
    text = 'text;strokeColor=none;fillColor=none;fontColor=#273F4B;fontFamily=Arial;fontSize=13;align=left;verticalAlign=middle'
    for identity, label, top, shade in [('bank1','Bank 1',24,'#287A72'),('bank2','Bank 2',58,'#415670'),('ports','Injection port',92,'#273F4B'),('crossing','Crossing',126,'#A35A31')]:
        kind = 'ellipse' if identity.startswith('bank') else 'rounded=0'
        marker_style = 'fillColor=#F6E0CF;strokeColor=#A35A31;strokeWidth=0.7' if identity=='crossing' else f'fillColor={shade};strokeColor=none'
        shape(identity+'-mark','',277,top+4,13,13,f'{kind};{marker_style}')
        shape(identity+'-label',label,297,top,97,22,text)
    ET.ElementTree(document).write(target,encoding='utf-8',xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drawio',default=str(Path(os.environ.get('LOCALAPPDATA',''))/'Programs/draw.io/draw.io.exe'))
    parser.add_argument('--inkscape',default=str(Path(os.environ.get('ProgramFiles',''))/'Inkscape/bin/inkscape.com'))
    args = parser.parse_args()
    folder = ROOT/'article/figures'
    draw(folder/'six_port.drawio')
    options = dict(cwd=folder,check=True,timeout=55,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    subprocess.run([args.drawio,'--export','--format','svg','--border','3','--output',str(folder/'six_port.svg'),str(folder/'six_port.drawio')],**options)
    subprocess.run([args.inkscape,'six_port.svg','--export-type=pdf','--export-filename=six_port.pdf'],**options)
    subprocess.run([args.inkscape,'six_port.svg','--export-type=pdf','--export-latex','--export-filename=six_port_overlay.pdf'],**options)


if __name__=='__main__':
    main()
