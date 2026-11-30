"""Download the optional, pinned static embedding experiment files (stdlib only)."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

MODEL = 'minishlab/potion-base-8M'
REVISION = 'bf8b056651a2c21b8d2565580b8569da283cab23'
FILES = {
    'config.json': '2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553',
    'tokenizer.json': 'e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50',
    'model.safetensors': 'f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, expected in FILES.items():
        path = args.output / filename
        if path.exists():
            payload = path.read_bytes()
        else:
            with urllib.request.urlopen(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}', timeout=60) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Embedding hash mismatch; existing files are never overwritten: ' + filename)
        if not path.exists():
            path.write_bytes(payload)
    provenance = {'model': MODEL, 'revision': REVISION, 'license': 'mit', 'files': FILES}
    manifest = args.output / 'source_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != provenance:
        raise ValueError('Existing embedding manifest differs; use a new directory')
    if not manifest.exists():
        manifest.write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
