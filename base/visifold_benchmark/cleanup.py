"""Remove trained parameters only for tested and audited jobs in this queue."""
import csv
import datetime
import json
import stat
from shared import DATASETS, HORIZONS, MODELS, OUT, SEED, log, runpath


def candidates(verified):
    """Require a successful exit marker written after the matching test outputs."""
    if not __debug__:
        return
    complete = set()
    for rec in verified:
        ds, h, model = rec['dataset'], rec['H'], rec['model']
        if rec['status'] != 'pass' or ds not in DATASETS or h not in HORIZONS:
            continue
        if model not in MODELS and (model, h) != ('VisiFold', 96):
            continue
        tag = f'{ds}_{h}_{model}'
        marker = OUT / 'control' / ('ARIMA.done' if model == 'ARIMA' else tag + '.done')
        folder = runpath(ds, h, model)
        if not marker.is_file() or (OUT / 'control' / (tag + '.fail')).exists():
            continue
        if folder.resolve() != folder or marker.resolve() != marker:
            continue
        done_time = marker.stat().st_mtime_ns
        evidence = ['config.json', 'selected.json', 'metrics.csv', 'horizons.csv', 'result.json']
        if model != 'ARIMA':
            evidence.append('epochs.csv')
        if not all((folder / f).is_file() and not (folder / f).is_symlink()
                   and (folder / f).stat().st_mtime_ns <= done_time for f in evidence):
            continue
        expected = (ds, h, model, SEED)
        records = [json.loads((folder / f).read_text()) for f in ('config.json', 'result.json')]
        if any((v['dataset'], v['H'], v['model'], v['seed']) != expected for v in records):
            continue
        complete.add((ds, h, model))
        filenames = ('parameters.npy',) if model == 'ARIMA' else ('best.pt', 'last.pt')
        for filename in filenames:
            yield folder / filename, done_time

    # One fit per dataset is shared across all three ARIMA horizons.
    for ds in DATASETS:
        if all((ds, h, 'ARIMA') in complete for h in HORIZONS):
            yield OUT / 'runs' / f'{ds}_arima111_train.npy', (OUT / 'control' / 'ARIMA.done').stat().st_mtime_ns


def cleanup(verified, *, apply=False):
    """Caller must hold report.lock when applying. No links or recursive deletion."""
    planned = []
    for path, done_time in candidates(verified):
        if not path.exists() or path.resolve() != path:
            continue
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_mtime_ns <= done_time:
            planned.append((path, info))
    if not apply or not planned:
        return planned
    with (OUT / 'results' / 'cleanup.csv').open('a', newline='') as fp:
        writer = csv.writer(fp)
        if fp.tell() == 0:
            writer.writerow(['removed_at', 'relative_path', 'bytes'])
        for path, info in planned:
            now = path.lstat()
            if (now.st_dev, now.st_ino, now.st_mtime_ns) != (info.st_dev, info.st_ino, info.st_mtime_ns):
                log('SKIP changed checkpoint', path)
                continue
            path.unlink()
            writer.writerow([datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                             str(path.relative_to(OUT)), info.st_size])
            fp.flush()
            log('REMOVED audited weights', path.name, path.parent.name, info.st_size)
    return planned
