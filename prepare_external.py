"""Download checksum-pinned external inputs. Review DATA_AND_LICENSES.md first."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import ssl
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REV = 'c0ec29395fdcf898de2aed8dc0b3e786dc2a37d3'
ASSET_REV = '1b92c3d02ca4354984fec961357db0bff7b32166'
SOURCES = {
    'robosuite': ('ARISE-Initiative/robosuite', 'aaa8b9b214ce8e77e82926d677b4d61d55e577ab'),
    'robocasa': ('robocasa/robocasa', '97a40605f4f4e9df8c70ca3a56fe3288b5bd3dc7'),
    'oopsieverse': ('UT-Austin-RobIn/oopsieverse', 'a739f99e94f32c3229ae6932299e2e0e8c065480'),
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url, dest, expected, ctx):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temporary = dest.with_suffix(dest.suffix + '.part')
        print('Downloading', dest.name, flush=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'CS283-reproduction'})
        with urllib.request.urlopen(request, context=ctx) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        if digest(temporary) != expected:
            raise ValueError(f'Checksum mismatch: {dest.name}; partial download retained, not extracted')
        temporary.replace(dest)
    if digest(dest) != expected:
        raise ValueError(f'Checksum mismatch: {dest}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download external inputs (~2.5 GB).')
    parser.add_argument('--cert', type=Path, help='Optional trusted CA bundle (TLS verification stays enabled).')
    args = parser.parse_args()
    if not args.download:
        parser.error('Pass --download after reviewing upstream data and asset terms.')
    ctx = ssl.create_default_context(cafile=str(args.cert) if args.cert else None)
    hashes = json.loads((ROOT / 'results/source_manifest.json').read_text())['archive_hashes']
    downloads = ROOT / 'downloads'; vendor = ROOT / 'vendor'; vendor.mkdir(exist_ok=True)
    for name, (repo, revision) in SOURCES.items():
        archive = downloads / (name + '.tar.gz')
        fetch(f'https://api.github.com/repos/{repo}/tarball/{revision}', archive, hashes[archive.name], ctx)
        with tarfile.open(archive) as source:
            source.extractall(vendor, filter='data')
    asset_root = vendor / 'robocasa-robocasa-97a4060/robocasa/models/assets'
    for name in ['objaverse', 'fixtures']:
        archive = downloads / (name + '.zip')
        fetch(f'https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/{ASSET_REV}/{name}.zip', archive, hashes[archive.name], ctx)
        destination = asset_root / 'objects' if name == 'objaverse' else asset_root
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                if name == 'objaverse' and not member.filename.startswith('objaverse/egg/'):
                    continue  # Preserve the reduced study scene, not the full object library.
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(f'Unsafe archive member: {member.filename}')
                source.extract(member, destination)
    data = json.loads((ROOT / 'results/data_manifest.json').read_text())
    for local, remote in [('pick_egg_all.hdf5', 'all_data.hdf5'), ('pick_egg_with_feedback.hdf5', 'with_live_feedback.hdf5')]:
        fetch(f'https://huggingface.co/datasets/ut-robin-lab/oopsieverse-demos/resolve/{REV}/paper_experiments/teleop_data/pick_egg/{remote}', ROOT / 'data' / local, data[local]['sha256'], ctx)
    print('Verified sources and data prepared. External inputs remain ignored by git.')


if __name__ == '__main__':
    main()
