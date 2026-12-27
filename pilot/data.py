"""Pinned inputs. Validate before parsing; never run third-party source."""

from pathlib import Path
import json, hashlib
from concurrent.futures import ThreadPoolExecutor

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def prepare(folder, offline=False, controls=True):
    folder.mkdir(exist_ok=True, parents=True)

    def fetch(name):
        meta = SOURCES[name]
        path = folder / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"Offline cache missing {path}")
            import requests
            from requests.adapters import HTTPAdapter

            with requests.Session() as client:
                client.mount("https://", HTTPAdapter(max_retries=3))
                r = client.get(meta["url"], timeout=90)
                r.raise_for_status()
                if hashlib.sha256(r.content).hexdigest() != meta["sha256"]:
                    raise ValueError("Upstream bytes changed: " + name)
                path.write_bytes(r.content)
        if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
            raise ValueError("Cache integrity error: " + name)
        return name, meta

    with ThreadPoolExecutor(3) as pool:
        return dict(
            pool.map(fetch, [n for n in SOURCES if controls or "_subset" not in n])
        )
