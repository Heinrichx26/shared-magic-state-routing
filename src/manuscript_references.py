"""Verify publication metadata and typeset the works cited in each document."""

import argparse
import csv
import html
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / 'data/literature'
ARCHIVE = SOURCES / 'manuscript_records.json'


def clean(text):
    return ' '.join(html.unescape(html.unescape(re.sub(r'<[^>]+>', '', text))).split())


def fetch(url):
    for attempt in range(3):
        try:
            response = requests.get(url, headers={'User-Agent': 'ManuscriptBibliography/1.0'}, timeout=30)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def verify(entry):
    key, identifier = entry['key'], entry['identifier']
    if identifier.startswith('arXiv:'):
        number = identifier.split(':')[1]
        url = 'https://arxiv.org/abs/' + number
        soup = BeautifulSoup(fetch(url).content, 'html.parser')
        tags = {name: [tag['content'] for tag in soup.select(f'meta[name="{name}"]')]
                for name in ('citation_title', 'citation_author', 'citation_date', 'citation_doi', 'citation_arxiv_id')}
        assert tags['citation_title'] and tags['citation_author'] and tags['citation_date']
        record = dict(title=clean(tags['citation_title'][0]), authors=tags['citation_author'],
                      year=int(tags['citation_date'][0][:4]), dates=tags['citation_date'], venue='arXiv',
                      publication_doi=tags['citation_doi'], kind='preprint', identifier=identifier, url=url,
                      abstract=clean(soup.select_one('blockquote.abstract').get_text(' ', strip=True)))
    else:
        item = fetch('https://api.crossref.org/works/' + identifier).json()['message']
        assert item['DOI'].lower() == identifier.lower()
        dates = {field: item[field]['date-parts'][0] for field in ('published', 'published-online', 'published-print', 'issued') if field in item}
        display = dates.get('published-print', dates['published'])
        authors = [(author.get('family', author.get('name', '')) + ', ' + author.get('given', '')).strip(', ')
                   for author in item['author']]
        record = dict(title=clean(item['title'][0]), authors=authors, year=display[0], dates=dates,
                      venue=clean(item['container-title'][0]), volume=item.get('volume',''),
                      pages=item.get('article-number') or item.get('page',''), kind=item['type'],
                      identifier=identifier, url='https://doi.org/' + identifier,
                      abstract=clean(item.get('abstract', '')))
    if key=='mwupdate' and not record['title']:
        publisher=fetch('https://theoryofcomputing.org/articles/v008a006/')
        soup=BeautifulSoup(publisher.content,'html.parser')
        record['title']=clean(soup.select_one('meta[name="citation_title"]')['content'])
        record['publisher_url']=publisher.url
    return key, record


def cited_keys(text):
    keys = [key.strip() for match in re.findall(r'\\cite\{([^}]+)\}', text) for key in match.split(',')]
    return list(dict.fromkeys(keys))


def document_text(name):
    source = ROOT / 'article'
    def expand(match):
        stem = match.group(1)
        if 'references' in stem or stem == 'journal_style':
            return ''
        path = source / (stem + '.tex')
        return re.sub(r'\\input\{([^}]+)\}', expand, path.read_text(encoding='utf-8'))
    return re.sub(r'\\input\{([^}]+)\}', expand, (source / (name + '.tex')).read_text(encoding='utf-8'))


def escape(value):
    replacements = {'&':r'\&', '_':r'\_', '%':r'\%', '#':r'\#', '$':r'\$', '−':'-', '‐':'-',
                    '–':'--', '—':'---', '’':"'", '“':'``', '”':"''", '⟩':r'$\rangle$', '√':r'$\sqrt{}$'}
    return ''.join(replacements.get(char, char) for char in unicodedata.normalize('NFC', value))


def name_for_bib(full_name):
    publisher_names = {'F Kam, John':'Kam J F', 'Fuhui Lin, Sophia':'Lin S F', 'Wee, B van':'van Wee B',
                       'Someren, J van':'van Someren J', 'Meter, Rodney Van':'Van Meter R',
                       'Silva, Nadish de':'de Silva N', 'Lee, Su-un':'Lee S U'}
    if full_name in publisher_names:
        return publisher_names[full_name]
    family, _, given = full_name.partition(', ')
    initials = ' '.join(word[0] for word in re.findall(r'[^\W\d_]+', given, re.UNICODE))
    return escape(f'{family} {initials}'.strip())


def format_entry(key, row):
    authors = [name_for_bib(author) for author in row['authors']]
    names = authors[0] + r' \emph{et al.}' if len(authors)>8 else ' and '.join([', '.join(authors[:-1]), authors[-1]]) if len(authors)>1 else authors[0]
    title = escape(row['title'])
    if row['kind']=='preprint':
        publication = r'\href{' + row['url'] + '}{' + row['identifier'] + '}'
    else:
        volume = r' \textbf{' + escape(row['volume']) + '}' if row['volume'] else ''
        location = re.sub(r'(?<=\d)-(?=\d)', '--', escape(row['pages'])) if row['pages'] else ''
        publication = r'\emph{' + escape(row['venue']) + '}' + volume + ' ' + location
        if key == 'edmonds':
            publication = r'In \emph{Combinatorial Optimization---Eureka, You Shrink!}, ed M J\"unger et al. (Springer), pp 11--26'
        if key == 'mason':
            publication = r'\emph{Proceedings of the London Mathematical Society}, ser. 3, \textbf{25} 55--74'
        title = r'\href{' + row['url'] + '}{' + title + '}'
    if key == 'gappriced':
        title = re.sub(r'\\\$\|T\\rangle\\\$', r'$\\lvert T\\rangle$', title)
    if key == 'markovweight':
        title = title.replace(r'\$[O(1/V), O(V)]\$', r'$[O(1/V),O(V)]$')
    return f"\\bibitem{{{key}}} {names} {row['year']} {title}. {publication.strip()}."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fetch','build'])
    parser.add_argument('--keys', nargs='+', help='Refresh only these entries in an existing archive.')
    options = parser.parse_args()
    if options.action == 'fetch':
        entries = list(csv.DictReader((SOURCES/'manuscript_sources.tsv').read_text(encoding='utf-8').splitlines(), delimiter='\t'))
        records = json.loads(ARCHIVE.read_bytes()) if options.keys else {}
        if options.keys:
            entries = [entry for entry in entries if entry['key'] in options.keys]
            assert {entry['key'] for entry in entries} == set(options.keys)
        with ThreadPoolExecutor(max_workers=4) as executor:
            records.update(executor.map(verify, entries))
        ARCHIVE.write_text(json.dumps(records, ensure_ascii=False, indent=1)+'\n',encoding='utf-8')
        print(f'Verified {len(records)} source records.')
        return
    records = json.loads(ARCHIVE.read_bytes())
    all_keys = set()
    for name, bibliography in [('main','references'),('supplementary','references_supplement')]:
        keys = cited_keys(document_text(name))
        all_keys.update(keys)
        lines = [r'\begin{thebibliography}{99}'] + [format_entry(key,records[key]) for key in keys] + [r'\end{thebibliography}']
        (ROOT / 'article' / (bibliography + '.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        recent = sum(records[key]['kind']=='journal-article' and records[key]['year'] in (2025,2026) for key in keys)
        qst = sum(records[key]['venue']=='Quantum Science and Technology' for key in keys)
        print(f'{name}: {len(keys)} references, {recent} recent journal papers, {qst} QST.')
    print('Unused source keys:', sorted(set(records)-all_keys))


if __name__ == '__main__':
    main()
