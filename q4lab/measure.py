"""Prepare a trusted local digest or sample Linux filesystem device counters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return dict(path=str(p), dev=s.st_dev, ino=s.st_ino, size=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def digest(path, record=None):
    key = identity(path)
    if record is None:
        data = dict(identity=key, sha256=sha(path))
    else:
        data = json.loads(Path(record).read_text(encoding='utf8'))
        if (not key['ino'] or not isinstance(data, dict) or data.get('identity') != key
                or not isinstance(data.get('sha256'), str)
                or not re.fullmatch('[0-9a-f]{64}', data['sha256'])):
            raise ValueError('invalid or stale digest, repeat independent verification')
    if identity(path) != key:
        raise ValueError('model changed during verification')
    return data


def counters(device):
    try:
        fields = (Path('/sys/dev/block') / device / 'stat').read_text().split()
        return int(fields[0]), int(fields[2])*512
    except (OSError, IndexError, ValueError):
        return None


class Phases:
    def __init__(self, result, mode, model, store):
        self.devices = {}
        for role, path in [('model', model), ('store', store)]:
            if path and mode == 'device-io':
                dev = Path(path).stat().st_dev
                key = f'{os.major(dev)}:{os.minor(dev)}' if hasattr(os, 'major') else 'unknown'
                self.devices.setdefault(key, []).append(role)
        self.rows = []
        result['measurement'] = dict(mode=mode, devices=self.devices, phases=self.rows,
                                     scope='filesystem block device, all users, unattributed')
        self.last = self.sample()

    def sample(self):
        return time.perf_counter(), {d: counters(d) for d in self.devices}

    def mark(self, name):
        start, before = self.last
        end, after = self.last = self.sample()
        delta = {}
        for d, old in before.items():
            new = after[d]
            delta[d] = None
            if old and new and all(b >= a for a,b in zip(old,new)):
                delta[d] = dict(read_ios=new[0]-old[0], read_bytes=new[1]-old[1])
        self.rows.append(dict(name=name, start=start, end=end, device_delta=delta))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('record', type=Path)
    args = parser.parse_args()
    data = digest(args.model)
    with args.record.open('x', encoding='utf8') as out:
        json.dump(data, out, indent=2)
    print(data['sha256'])
