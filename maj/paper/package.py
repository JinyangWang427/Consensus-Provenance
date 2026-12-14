"""Prepare the voting study without website, repository history or raw responses.
Run from a staged checkout after bash maj/paper/build.sh.
"""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/voting-review'
PAPER=ROOT/'maj/paper'

def run(*args):
    return subprocess.check_output(args,cwd=ROOT)

def inspect(name,data):
    if name.endswith('.pdf'):
        raw=run('pdfinfo',str(ROOT/name))+run('pdftotext',str(ROOT/name),'-')
    else:
        raw=data
    if re.search(rb'/(?:home|cpfsprod|Users)/[^\s/]+/|gh[pousr]_\w{32,}|github_pat_\w{36,}|BEGIN [\w ]*PRIVATE KEY',raw):
        raise ValueError(f'Inspect {name} for an identifying path or private material')
    if name=='maj/paper/main.pdf':
        if b'??' in raw or not re.search(rb'^Author:[ \t]*$',raw,re.M):
            raise ValueError('Check references and PDF metadata')
        text=run('pdftotext','-layout',str(PAPER/'main.pdf'),'-')
        body=b''.join(text.split(b'\f')[:8])
        if b'Conclusion' not in body or b'Limitations' not in text or b'Anonymous ACL' not in body:
            raise ValueError('Check paper length, anonymity and limitations')

def pack(name,files):
    with ZipFile(OUT/name,'w',ZIP_DEFLATED) as z:
        for key,content in sorted(files.items()):
            z.writestr(key,content)
    with ZipFile(OUT/name) as z:
        if z.testzip() is not None:
            raise ValueError(name)
    print(name,len(files),'files')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    software={'README.md':b'# Anonymous voting score artifact\n\nStart with [the reproduction guide](maj/REPRODUCE.md). Extract both archives into this folder. Run python3 -B -m maj.verify_paper from here.\n'}
    scores={}
    for name in run('git','ls-files','-z','maj','results/maj','requirements.txt','downstream/download.py').decode().split('\0'):
        if not name or name in {'maj/paper/package.py','maj/site_data.py'}:
            continue
        path=ROOT/name
        if path.is_symlink() or path.suffix not in {'.pdf','.tex','.sty','.bst','.json','.py','.sh','.txt','.bib','.md','.png'}:
            raise ValueError(name)
        data=path.read_bytes()
        inspect(name,data)
        if name=='maj/paper/main.pdf':
            shutil.copyfile(path,OUT/'paper.pdf')
        elif name.startswith('results/maj/'):
            scores[name]=data
        else:
            software[name]=data
    for required,files in [('maj/paper/main.tex',software),('results/maj/gain.json',scores)]:
        if required not in files:
            raise ValueError('Stage study files first')
    pack('software.zip',software)
    pack('results.zip',scores)
    files=['paper.pdf','software.zip','results.zip']
    (OUT/'SHA256SUMS').write_text(''.join(hashlib.sha256((OUT/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
    print('Anonymous review artifacts written under data/voting-review')

if __name__=='__main__':
    main()
