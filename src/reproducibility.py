"""Verify and hash the completed manuscript, inputs and numerical results."""

import hashlib
import json
import re
from pathlib import Path

import fitz

from inputs import verify_inputs
from manuscript_references import ARCHIVE, cited_keys, document_text
from summarize import ROOT, read_results
from verify_delivery import verify as verify_delivery


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_with_hashes(paths):
    return {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
            for path in sorted(paths)}


def check_paper(latex_dir, numerical):
    records = json.loads(ARCHIVE.read_bytes())
    queues = numerical['queues']['bottleneck']['median_final_backlog']
    sample = next(row for row in numerical['model']['selection'] if row['n'] == 8192)
    assert sample['radial_target'] == 31 and sample['target'] == 9
    assert numerical['model']['enumeration_ablation']['reduced_vertices'] == 300
    total_counts = numerical['traces']['all_port_counts']
    plan_count = numerical['compiler']['plans']
    article_dir = ROOT / 'article'
    frontier = json.loads((ROOT/'results/assessment/full/frontier.json').read_bytes())
    assert frontier['complete'] and len(frontier['configurations']) == 180
    rows = frontier['configurations']
    assert all(row['rate_matching'] >= row['bank'] - 1e-9 and row['moment'] <= row['bank'] + 1e-9 for row in rows)
    assert max(row['rate_matching']/row['bank'] for row in rows) > 3.3
    layout_a = next(row for row in frontier['design'] if row['sites'] == [1, 2, 3, 5, 6])
    assert abs(layout_a['bank'] - 5/24) < 1e-12 and abs(layout_a['moment'] - 7/36) < 1e-12
    stage_rows = json.loads((ROOT/'results/assessment/full/protocol_yields.json').read_bytes())['rows']
    acceptance_source = document_text('main')
    assert acceptance_source.count('AI disclosure statement.') == 1
    operational = verify_delivery(ROOT/'results/assessment/full')
    for noise in sorted({row['noise'] for row in stage_rows}):
        entries = sorted((row for row in stage_rows if row['noise']==noise),key=lambda row:row['repetitions'])
        percentages = [100*row['accepted']/row['shots'] for row in entries]
        differences = [abs(percent-100*row['author_accepted']/row['author_shots']) for percent,row in zip(percentages,entries)]
        cells = [f'{noise:.4f}',*(f'{percent:.2f}' for percent in percentages),f'{max(differences):.2f}']
        assert ' & '.join(cells) in acceptance_source.replace('\\textbf{0.44}','0.44')
    checks = {}
    for name, bib_file, terms in [
        ('main', 'references', ['Certifying magic-state delivery',
                                f"{queues['product_tie']:,.0f}", f'{total_counts[1]:,}', str(plan_count),
                                f"{int(operational['frozen']['totals']['selected']):,}",
                                f"{int(operational['rotating']['totals']['rotating']):,}", '64,307','63,057','1.54%','6.62%','6.19%','0.8778%','1,351,696']),
        ('supplementary', 'references_supplement', ['92,295', '3,024', f'{total_counts[2]:,}', '52,666','12,656','21,626,896','1,089,526'])]:
        source = document_text(name)
        assert not re.search(r'\b(TODO|FIXME|XXX|TBD|rather than|not only)\b', source, re.I)
        keys = cited_keys(source)
        items = re.findall(r'\\bibitem\{([^}]+)\}', (article_dir / (bib_file+'.tex')).read_text(encoding='utf-8'))
        assert items == keys and all(key in records for key in keys)
        assert all(',' not in group for group in re.findall(r'\\cite\{([^}]+)\}',source))
        labels = re.findall(r'\\label\{([^}]+)\}', source)
        assert len(labels) == len(set(labels))
        assert set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', source)) <= set(labels)
        log = (latex_dir/(name+'.log')).read_text(encoding='utf-8',errors='replace')
        assert not re.search(r'undefined|multiply defined|Overfull \\[hv]box|Missing character|Rerun to get',log,re.I)
        pdf = latex_dir / (name+'.pdf')
        with fitz.open(pdf) as document:
            pages = [page.get_text() for page in document]
            flat = re.sub(r'\s+', ' ', ' '.join(pages))
            assert not document.metadata.get('author')
            assert all(term in flat for term in terms), [term for term in terms if term not in flat]
            assert '??' not in flat and all(len(page.strip())>100 for page in pages)
            (latex_dir/(name+'.txt')).write_text('\n\f\n'.join(pages),encoding='utf-8')
            checks[name] = dict(path=pdf.relative_to(ROOT).as_posix(), pages=len(pages),
                                selectable_text_characters=sum(map(len,pages)), sha256=digest(pdf),
                                references=len(keys), journals=sum(records[key]['kind']=='journal-article' for key in keys),
                                recent_journals=sum(records[key]['kind']=='journal-article' and records[key]['year'] in (2025,2026) for key in keys),
                                qst=sum(records[key]['venue']=='Quantum Science and Technology' for key in keys),
                                preprints=sum(records[key]['kind']=='preprint' for key in keys))
    figures = ['six_port', 'workflow', 'design_decision', 'evidence_landscape', 'recording_decision', 'circuit_latency','compiler_decisions']
    for stem in figures:
        with fitz.open(article_dir/'figures'/(stem+'.pdf')) as document:
            assert len(document)==1 and len(document[0].get_text().strip())>30
        assert (article_dir/'figures'/(stem+'.svg')).is_file()
    assert (article_dir/'figures/six_port_overlay.pdf_tex').is_file()
    assert (article_dir/'figures/six_port.drawio').is_file()
    assert (article_dir/'figures/workflow_overlay.pdf_tex').is_file()
    assert (article_dir/'figures/workflow.drawio').is_file()
    return checks


def main():
    result_dir = ROOT / 'results' / 'full'
    latex_dir = ROOT / 'results' / 'latex'
    results = read_results(result_dir)
    original_manifest = json.loads((result_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert original_manifest['complete']

    robust = json.loads((result_dir / 'robust_placement.json').read_text(encoding='utf-8'))
    robust_certificate = json.loads((result_dir / 'dependence_placement_certificate.json').read_text(encoding='utf-8'))
    placement_certificate = json.loads((result_dir / 'placement_certificate.json').read_text(encoding='utf-8'))
    compiler = json.loads((result_dir / 'compiler_layout_projection.json').read_text(encoding='utf-8'))

    assert robust['globally_optimal'] and robust['lower'] == robust['upper'] == '35/264'
    assert robust['evaluations'] == 2 and robust['verified_upper_portfolios'] == 19_600
    assert robust['verified_feasible_groups'] == 127
    assert robust_certificate['lower'] == robust_certificate['upper'] == '35/264'
    assert robust_certificate['globally_optimal']
    assert placement_certificate['lower'] == placement_certificate['upper'] == '2293/13312'
    assert len(compiler['records']) == 3
    core_layout = compiler['records'][0]
    assert core_layout['baseline_rate'] == '2/7' and core_layout['best_rate'] == '5/14'
    assert core_layout['direct_scan_best_rate'] == '5/14' and core_layout['direct_site_bound_checks'] == 26

    decisions = json.loads((result_dir / 'compiler_decisions.json').read_text(encoding='utf-8'))
    assert len(decisions['records']) == 400 and decisions['distinct_rank_tables'] == 86
    expected_rows = {'rate': (650, 100.0, 8.51, 47.5, 105.9), 'marginal': (198, 32.2, 1.13, 17.3, 27.4),
                     'product': (198, 31.5, 0.20, 5.2, 12.2), 'bank': (198, 0.0, 0.0, 0.0, 0.0)}
    for key, row in expected_rows.items():
        worst = sorted(record[key]['worst_time_increase_pct'] for record in decisions['records'])
        ties = sorted(record[key]['ties'] for record in decisions['records'])
        mean = sum(record[key]['mean_time_increase_pct'] for record in decisions['records']) / 400
        loss = 100 * sum(value > 1e-9 for value in worst) / 400
        p90 = worst[359] + (worst[360] - worst[359]) * 0.1
        observed = ((ties[199] + ties[200]) / 2, round(loss, 1), round(mean, 2), round(p90, 1), round(worst[-1], 1))
        assert observed == row, (key, observed)

    numerical = json.loads((ROOT/'results/assessment/full/assessment_summary.json').read_bytes())
    assert numerical['complete']
    for stem,submission in [('main','01_Manuscript'),('supplementary','04_Supplementary_material'),('cover_letter','00_Cover_letter')]:
        article_pdf=ROOT/'article'/(stem+'.pdf')
        assert digest(article_pdf)==digest(latex_dir/(stem+'.pdf'))==digest(ROOT/'article/submission'/(submission+'.pdf'))
        assert digest(ROOT/'article'/(stem+'.log'))==digest(latex_dir/(stem+'.log'))
    pdf_checks = check_paper(latex_dir,numerical)
    from verify_workload import verify_workload
    operational_checks=verify_workload(ROOT/'results/assessment/full')
    for stem,source in [('main','01_Manuscript'),('supplementary','04_Supplementary_material')]:
        assert pdf_checks[stem]['sha256']==digest(ROOT/'article/submission'/(source+'.pdf'))

    source_paths = list((ROOT / 'src').glob('*.py'))
    input_paths = [path for path in (ROOT / 'data').rglob('*') if path.is_file()]
    article_paths = [path for path in (ROOT / 'article').rglob('*')
                     if path.is_file() and path.suffix.lower() in {'.tex', '.cls', '.pdf', '.pdf_tex', '.svg', '.drawio'}]
    numerical_paths = [path for path in result_dir.iterdir()
                       if path.is_file() and path.name != 'reproducibility_manifest.json']
    figure_paths = [path for path in (ROOT / 'article' / 'figures').iterdir() if path.is_file()]

    record = dict(
        complete=True,
        study='Certifying magic-state delivery in lattice surgery from partially synchronized factory records',
        exact_checks=dict(heterogeneous_marginal_portfolio='35/264', portfolio_evaluations=2,
                          residual_upper_checks=19_600, verified_port_groups=127,
                          independent_yield_portfolio='2293/13312',
                          public_layout_projection_baseline='2/7',
                          public_layout_projection_optimized='5/14',
                          public_layout_candidate_scan=26),
        full_experiment_run=dict(elapsed_seconds=original_manifest['elapsed_seconds'],
                                 worker_processes=original_manifest['workers'],
                                 results=original_manifest['results'],
                                 design_sha256=original_manifest['design_sha256']),
        input_verification=verify_inputs(ROOT),
        pdf=pdf_checks, measurement_checks=operational_checks,
        source_sha256=files_with_hashes(source_paths),
        input_sha256=files_with_hashes(input_paths),
        article_source_and_figure_sha256=files_with_hashes(article_paths),
        final_figure_sha256=files_with_hashes(figure_paths),
        added_evidence_sha256=files_with_hashes((ROOT/'results/assessment/full'/name for name in (
            'flat_validation.json','recording_choice.json','recording_audit.json','markov_stress.json',
            'frozen_runs.json','frozen_replay.json','partial_calibration.json','rotating_runs.json','rotating_replay.json',
            'layout_dominance.json','batch_completion.json','gradient_task.json','gradient_sensitivity.json','gradient_ensemble.json',
            'gradient_retries.json','completion_fluctuations.json','renewal_validation.json','dispatch_validation.json','application_summary.json',
            'interleaved_shots.json','geometry_records.json','validation_scores.json','buffer_models.json','storage_channel.json',
            'storage_execution.json','noisy_storage_jobs.json','persistent_jobs.json','domain_transfer.json'))),
        full_result_sha256=files_with_hashes(numerical_paths),
        note='The historical full-run manifest records experiment-source hashes at run time. This final record separately hashes all current sources and additional results generated after that run.')
    target = result_dir / 'reproducibility_manifest.json'
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Verified full results, exact certificates, source data, and both PDFs.')
    print('Saved', target.relative_to(ROOT), 'with', len(input_paths), 'input files and', len(numerical_paths),
          'full-result files.')


if __name__ == '__main__':
    main()
