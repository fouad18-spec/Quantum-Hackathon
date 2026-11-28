"""Package source and measured artifacts without environments or data caches."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root=Path(__file__).resolve().parent.parent
    if not (root/'results/REPORT.html').exists():
        raise FileNotFoundError('Generate the final report before packaging.')
    files=[]
    for pattern in ['quantum_pilot/*.py','tests/*.py','docs/*.md','results/*',
                    'README.md','requirements*.txt','run.ps1','pytest.ini',
                    'data/source.json','data/split_manifest.json']:
        files.extend(p for p in root.glob(pattern) if p.is_file() and p.name!='artifact_manifest.json')
    files=sorted(set(files))
    manifest={str(p.relative_to(root)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
    mp=root/'results/artifact_manifest.json'
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    files.append(mp)
    target=root/'Quantum_Pilot_Project.zip'
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,p.relative_to(root))
    print(f'Saved {target.name}: {len(files)} files, {target.stat().st_size/1e6:.1f} MB')


if __name__=='__main__':
    main()
