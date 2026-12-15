"""Separate test streams for alternating exchanges and depth ablation."""

import argparse
import json

from replay import OUT
from validation import run


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'alternating_smoke.json').read_bytes())['verified']
    result = run(mode=='full',alternate=True)
    (OUT/f'alternating_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
