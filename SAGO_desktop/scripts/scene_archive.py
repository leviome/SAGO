"""Download the pinned FastGS archive for a Desktop replay."""
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


def install_scenes(models, url, sha256, archive_root):
    """Install the verified archive once, leaving existing reconstructions alone."""
    if models.exists():
        return
    models.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {url}', flush=True)
    with tempfile.TemporaryDirectory(dir=models.parent) as staging:
        archive = Path(staging) / 'scenes.zip'
        digest = hashlib.sha256()
        with urlopen(url, timeout=120) as response, archive.open('wb') as out:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError('FastGS archive checksum mismatch')
        with ZipFile(archive) as z:
            z.extractall(staging)
        (Path(staging) / archive_root).rename(models)
