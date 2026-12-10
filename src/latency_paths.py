from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def cohort_dir(scale, search=False, spin=False):
    name = 'spin' if spin else 'search' if search else 'suite'
    return ROOT/'results/assessment'/scale/('renewal_v2_'+name)
