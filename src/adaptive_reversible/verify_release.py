"""Check the public archive and the principal paper claims with the standard library."""
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'K48'


def read(name):
    return json.loads((ROOT / name).read_text())


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        require(digest(line[66:]) == line[:64], line[66:])
    frozen, run = read('freeze.json'), read('run.json')
    public, original = read('locked.json'), read('locked-original.json')
    for name, sha in {**frozen['files'], **public['sha256']}.items():
        require(digest(name) == sha, name)
    require(frozen['source_sha256'] == digest('sealed.json'), 'source seal')
    require(original['utc'] == public['utc'], 'scoring timestamp')
    require(original['sha256'].keys() == public['sha256'].keys(), 'file set')
    changed = {k for k, v in original['sha256'].items() if public['sha256'][k] != v}
    require(changed == {'run.json'}, 'only the usage-redacted run ledger may differ')
    require(digest('freeze.json') == run['commitment'], 'job commitment')
    utc = lambda value: datetime.fromisoformat(value.replace('Z', '+00:00'))
    readback = read('readback.json')
    for key in ('scout', 'pilot', 'refine'):
        job = run['jobs'][key]
        receipt = readback[key]
        require(job['job'] == receipt['job'] and receipt['backend'] == 'ibm_kingston', key)
        require(receipt['verified_digest'] == run['commitment'], key)
        require(receipt['all_marginals_match'] and receipt['status'] == 'DONE', key)
        require(receipt['quantum_seconds'] == job['charge'], key)
        require(len(job['entries']) == receipt['PUBs'], key)
        times = job['timestamps']
        require(utc(frozen['utc']) < utc(times['created']) < utc(times['finished'])
                < utc(public['utc']), key)
    require(sum(j['quantum_seconds'] for j in readback.values()) == 52, 'charge')
    require(sum(j['PUBs'] for j in readback.values()) == 61, 'group count')
    results, classical = read('scores.json'), read('ideal.json')['first']
    rows = results['rows']
    require(len(rows) == 48 and [r['index'] for r in rows] == list(range(1, 49)), 'indices')
    for edge in ('none', '0-1', '1-2'):
        require(sum(r['edge'] == edge for r in rows) == 16, 'stratum size')
    require(len({x['sha256'] for x in classical.values()}) == 1, 'shared ideal records')
    means = {}
    for name, reported in results['scores'].items():
        h = [r[name] for r in rows]
        means[name] = mean(h)
        require(math.isclose(means[name], reported['H']['mean'], abs_tol=1e-14), name)
        require(math.isclose(mean(x*x for x in h), reported['H2'], abs_tol=1e-14), name)
    for name, wins in [('empirical', 41), ('bic', 33), ('bayes', 32), ('raw', 48)]:
        require(sum(r['quantum'] < r[name] for r in rows) == wins, name)
    require(sum(r['pooled'] < r['individual'] for r in rows) == 26, 'pooling')
    q = means['quantum']
    require(all(q < means[k] for k in classical), 'accuracy criterion')
    require(means['raw'] > max(means['bic'], means['bayes']), 'raw comparison')
    require(all(run['total_s'] > x['first_process_s'] for x in classical.values()), 'runtime')
    require(math.isclose(results['timing']['elapsed_s'], run['total_s']), 'elapsed time')
    print('Verified public file digests, original estimate hashes and stored job receipts.')
    print(f"Mean H {q:.9f} vs {means['bayes']:.9f}, reduction {1-q/means['bayes']:.3%}")
    print(f"Elapsed {run['total_s']:.3f} s vs {classical['bayes']['first_process_s']:.6f} s")
    print('Accuracy passed. Joint accuracy and runtime failed.')


if __name__ == '__main__':
    check()
