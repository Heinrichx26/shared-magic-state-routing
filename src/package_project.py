"""Build a self-contained, hash-indexed research handoff archive."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from summarize import ROOT


def selected_files():
    files = [ROOT / 'README.md', ROOT / 'REPRODUCING.md', ROOT / 'requirements.txt', ROOT / 'requirements-assessment.txt']
    files.extend(path for path in (ROOT / 'src').glob('*.py'))
    files.extend((ROOT / 'src').glob('*.patch'))
    files.extend(path for path in (ROOT / 'data').rglob('*') if path.is_file())
    files.extend(path for path in (ROOT / 'article').rglob('*')
                 if path.is_file() and 'submission' not in path.parts and 'results' not in path.parts and path.suffix.lower() in {'.tex', '.cls', '.pdf', '.pdf_tex', '.svg', '.drawio', '.zip'})
    files.extend(path for path in (ROOT / 'results' / 'full').iterdir() if path.is_file())
    files.extend(path for path in (ROOT / 'results' / 'assessment').rglob('*') if path.is_file()
                 and path.suffix.lower() in {'.json', '.gz', '.md', '.pdf', '.svg', '.png'})
    files.extend((ROOT / 'results' / 'latex' / name for name in ('main.pdf', 'supplementary.pdf', 'cover_letter.pdf')))
    return sorted(set(path.resolve() for path in files), key=lambda path: path.relative_to(ROOT).as_posix())


def manuscript_files():
    article = ROOT/'article'
    visited = set()
    queue = [article/'main.tex', article/'supplementary.tex',
             article/'cover_letter.tex', article/'title_page.tex']
    while queue:
        source = queue.pop()
        if source in visited:
            continue
        visited.add(source)
        text = source.read_text(encoding='utf-8')
        queue.extend(article/(name+'.tex') for name in re.findall(r'\\input\{([^}]+)\}',text))
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):
            visited.add(article/'figures'/(name+'.pdf'))
    visited.add(article/'iopjournal.cls')
    return {path:path.relative_to(article).as_posix() for path in visited}


def computation_files():
    paths = [ROOT/'REPRODUCING.md',ROOT/'requirements.txt',ROOT/'requirements-assessment.txt']
    for folder in ('src','data/physical_inputs','data/compiled_arithmetic','data/qasmbench','data/cultivation','data/compiler_layouts','data/gradient_inputs','data/search_inputs','data/spin_inputs'):
        paths.extend(path for path in (ROOT/folder).rglob('*') if path.is_file() and '__pycache__' not in path.parts and path.name not in {'submission_materials.py','native_latency.py','latency_persistence.py'})
    paths.extend((ROOT/'data').glob('*.json'))
    paths.extend((ROOT/'data/literature').glob('manuscript_*'))
    superseded={'runtime_closed_loop','closed_loop','search_loop','renewal_suite','renewal_search'}
    for scale in ('smoke','full'):
        paths.extend(path for path in (ROOT/'results/assessment'/scale).rglob('*')
                     if path.is_file() and path.suffix in {'.json','.gz'} and path.name!='assessment_manifest.json' and superseded.isdisjoint(path.parts))
    paths.extend(ROOT/'results/full'/name for name in ('compiler_decisions.json','compiler_queues.json'))
    for stem in ('six_port','six_port_overlay','design_decision','workflow','workflow_overlay','evidence_landscape','recording_decision','circuit_latency','compiler_decisions'):
        paths.extend((ROOT/'article/figures').glob(stem+'.*'))
    return {path:path.relative_to(ROOT).as_posix() for path in paths}


def write_bundle(archive, files):
    entries = []
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=8) as bundle:
        for source, relative in sorted(files.items(), key=lambda item:item[1]):
            payload = source.read_bytes()
            bundle.writestr(relative, payload)
            entries.append(dict(path=relative, size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    print(f'Wrote {archive.relative_to(ROOT)} ({archive.stat().st_size:,} bytes, {len(entries)} files).')
    return dict(archive=archive.name, archive_size_bytes=archive.stat().st_size, archive_sha256=archive_hash,
                file_count=len(entries), contents=entries)


def main():
    output_dir = ROOT / 'results' / 'delivery'
    output_dir.mkdir(parents=True, exist_ok=True)
    full_files = {path:path.relative_to(ROOT).as_posix() for path in selected_files()}
    research = write_bundle(output_dir/'shared-magic-state-routing-reproducibility.zip',full_files)
    sources = write_bundle(output_dir/'qst-manuscript-sources.zip',manuscript_files())
    computational_files = computation_files()
    computational_files[ROOT/'REPRODUCING.md'] = 'README.md'
    computational = write_bundle(output_dir/'qst-computational-supplement.zip',computational_files)
    for name,index in [('package_manifest',research),('manuscript_manifest',sources),('computation_manifest',computational)]:
        (output_dir/(name+'.json')).write_text(json.dumps(index,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (output_dir/'SHA256SUMS.txt').write_text(''.join(f'{item["archive_sha256"]}  {item["archive"]}\n' for item in (research,sources,computational)),encoding='ascii')


if __name__ == '__main__':
    main()
