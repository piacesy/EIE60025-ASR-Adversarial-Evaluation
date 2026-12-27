"""Refresh known file digests and zip only the files listed in SHA256SUMS."""
import hashlib
from pathlib import Path
import os
import tempfile
import zipfile


def main():
    base = Path(__file__).resolve().parents[2]
    manifest = base / 'SHA256SUMS'
    paths = [line.split('  ', 1)[1] for line in manifest.read_text(encoding='utf-8').splitlines()]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError('Missing or duplicate entries')
    hashes = {}
    for name in paths:
        f = base / name
        if (not f.is_file() or f.resolve() != f or not f.is_relative_to(base)
                or f == manifest or '..' in Path(name).parts or Path(name).is_absolute()):
            raise ValueError(name)
        hashes[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    blob = ''.join(f'{value}  {name}\n' for name, value in hashes.items()).encode()
    target = base.parent / (base.name + '_materials.zip')
    with tempfile.TemporaryDirectory(dir=base.parent) as d:
        tmp = Path(d) / target.name
        sums = Path(d) / 'SHA256SUMS'
        sums.write_bytes(blob)
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name in paths:
                info = zipfile.ZipInfo.from_file(base / name, base.name + '/' + name)
                info.create_system = 3
                info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
                z.writestr(info, (base/name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            z.write(sums, base.name + '/SHA256SUMS')
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None or len(z.namelist()) != len(paths)+1:
                raise ValueError('Archive integrity failure')
            for name, expected in hashes.items():
                if hashlib.sha256(z.read(base.name + '/' + name)).hexdigest() != expected:
                    raise ValueError(name)
        os.replace(sums, manifest)
        os.replace(tmp, target)
    print(target.name, len(paths)+1, 'files', target.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
