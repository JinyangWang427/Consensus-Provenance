"""Build anonymous local review files. Run after staging authored files and compiling."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'ACL-submission'
PAPER=ROOT/'paper'


def safe_text(raw,name):
    patterns=(rb'/(?:home|cpfsprod|Users)/[A-Za-z_.-]+/',rb'github_pat_\w{36,}',
              rb'gh[pousr]_\w{32,}',rb'-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY')
    if any(re.search(pattern,raw) for pattern in patterns):
        raise ValueError(f"Inspect {name} for a local path or secret")


def check(path,data):
    if path.suffix=='.pdf':
        text=subprocess.check_output(['pdftotext',str(path),'-'])
        meta=subprocess.check_output(['pdfinfo',str(path)])
        safe_text(text+meta,path)
        if path.name=='manuscript.pdf':
            if re.search(rb'^Author:\s*[^\s]',meta,re.M) and not re.search(rb'^Author:[ \t]*$',meta,re.M):
                raise ValueError("Non-empty manuscript author metadata")
            if b'??' in text:
                raise ValueError("Possible missing cross-reference")
            pages=text.split(b'\f')
            if not any(b'Conclusion' in page for page in pages[:8]):
                raise ValueError("Body extends past the eighth page")
            if len(pages)>8 and b'Limitations' not in b''.join(pages[:8]):
                # If the body fills page 8, the next page must open with Limitations.
                layout=subprocess.check_output(['pdftotext','-f','9','-l','9','-layout',str(path),'-'])
                if not re.match(rb'\s*(?:[0-9]+\s+)?Limitations\b',layout):
                    raise ValueError("Check that the conclusion ends by page eight")
            if b'Limitations' not in text:
                raise ValueError("Limitations missing")
    elif path.suffix=='.gz':
        safe_text(gzip.decompress(data),path)
    elif path.suffix=='.npz':
        with zipfile.ZipFile(path) as f:
            for name in f.namelist():
                safe_text(f.read(name),name)
    else:
        safe_text(data,path)


def archive(file,items):
    with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(items.items()):
            member=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            member.external_attr=0o100644<<16
            z.writestr(member,data,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(file) as z:
        if z.testzip() is not None:
            raise ValueError("Damaged archive")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    software={'README.md':(PAPER/'reviewer_guide.md').read_bytes()}
    results={}
    paths=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    for name in paths:
        if not name or name in ('README.md','HUMAN_VOTES.md','.gitignore','paper/make_submission.py',
            'paper/reviewer_guide.md','paper/all_evidence.pdf','confirmation/validation.pdf'):
            continue
        if name.startswith(('data/','prospective/','docs/','.github/','maj/','results/maj/')):
            continue
        path=ROOT/name
        if path.is_symlink() or path.suffix not in ('.py','.json','.jsonl','.md','.tex','.bib',
                '.txt','.bst','.sty','.gz','.npz','.pdf','.sh'):
            raise ValueError(f"Inspect unexpected archive file {name}")
        data=path.read_bytes()
        check(path,data)
        if name=='paper/manuscript.pdf':
            (OUT/'ACL-paper.pdf').write_bytes(data)
            continue
        is_result=name.startswith('results/') or (
            name.startswith('confirmation/') and path.suffix in ('.gz','.json','.npz'))
        (results if is_result else software)[name]=data
    if 'results/opposition.json' not in results or 'paper/intro.tex' not in software:
        raise ValueError('Stage results and paper sources before packaging')
    archive(OUT/'ACL-software.zip',software)
    archive(OUT/'ACL-data.zip',results)
    title=(PAPER/'main.tex').read_text().split(r'\title{')[1].split('}')[0]
    abstract=(PAPER/'intro.tex').read_text().split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].strip()
    if len(abstract.split())>200 or re.search(r'[\\$]',abstract):
        raise ValueError('Check the abstract in plain text')
    (OUT/'metadata.txt').write_text(title+'\n\n'+abstract+'\n')
    names=['ACL-paper.pdf','ACL-software.zip','ACL-data.zip','metadata.txt']
    (OUT/'SHA256SUMS').write_text(''.join(
        hashlib.sha256((OUT/name).read_bytes()).hexdigest()+'  '+name+'\n' for name in names))
    print(len(abstract.split()),'abstract words,',len(software),'software files and',len(results),'derived data files.')


if __name__=='__main__':
    main()
