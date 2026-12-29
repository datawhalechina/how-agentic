"""Check the reader bundle without starting models, downloading assets or running training."""
from pathlib import Path
from urllib.parse import urlsplit, unquote
import ast
import codecs
import json
import os
import re
from check_site import check

ROOT=Path(__file__).resolve().parents[1]
SKIP={'upstream','reference','results','teaching','example','examples','assets','data','__pycache__'}
GUIDE_SKIP={'upstream','source','delivery_source'}
SCAN_SKIP={'_site','.git','.local','.cache','.pytest_cache','.ruff_cache','.mypy_cache',
           '__pycache__','.venv','venv','node_modules','.runtime','checkpoints','runs'}
BINARY_SUFFIXES={'.png','.jpg','.jpeg','.gif','.webp','.ico','.bmp','.tif','.tiff',
                 '.pdf','.mp4','.mov','.avi','.mkv','.webm','.mp3','.wav','.ogg','.flac',
                 '.npz','.npy','.pyc','.pyo','.so','.dylib','.dll','.exe','.zip','.gz',
                 '.tar','.bz2','.xz','.7z','.safetensors','.ckpt','.pt','.pth',
                 '.sqlite','.sqlite3','.db','.woff','.woff2','.ttf','.otf'}
MAX_SCAN_BYTES=5*1024*1024

def scan_credentials() -> list[str]:
    """Heuristically scan text files for sk-* keys and PEM private-key markers."""
    errors: list[str]=[]

    def onerror(error: OSError) -> None:
        path=Path(error.filename) if error.filename else ROOT
        try:rel=path.relative_to(ROOT)
        except ValueError:rel=path
        errors.append(f'Failed to scan: {rel}: {error}')

    for directory, dirs, filenames in os.walk(ROOT, onerror=onerror):
        directory=Path(directory)
        kept=[]
        for name in dirs:
            path=directory/name
            rel=path.relative_to(ROOT)
            if path.is_symlink():
                errors.append(f'Failed to scan: {rel}: symbolic link')
            elif name not in SCAN_SKIP:
                kept.append(name)
        dirs[:]=kept
        for name in filenames:
            p=directory/name
            rel=p.relative_to(ROOT)
            try:
                if p.is_symlink():
                    errors.append(f'Failed to scan: {rel}: symbolic link')
                    continue
                if not p.is_file():continue
            except OSError as error:
                errors.append(f'Failed to scan: {rel}: {error}')
                continue
            if set(rel.parts)&SCAN_SKIP or p.name=='.env' or p.suffix.lower() in BINARY_SUFFIXES:continue
            try:
                size=p.stat().st_size
                if size>MAX_SCAN_BYTES:
                    errors.append(f'Failed to scan: {rel}: exceeds {MAX_SCAN_BYTES}-byte limit')
                    continue
                data=p.read_bytes()
            except OSError as error:
                errors.append(f'Failed to scan: {rel}: {error}')
                continue
            try:
                if data.startswith((codecs.BOM_UTF32_LE,codecs.BOM_UTF32_BE)):
                    errors.append(f'Failed to scan: {rel}: UTF-32 encoding is not supported')
                    continue
                if data.startswith((codecs.BOM_UTF16_LE,codecs.BOM_UTF16_BE)):
                    text=data.decode('utf-16')
                else:
                    if b'\x00' in data:
                        errors.append(f'Failed to scan: {rel}: contains NUL bytes')
                        continue
                    text=data.decode('utf-8-sig')
            except UnicodeDecodeError:
                errors.append(f'Failed to scan: {rel}: not valid UTF-8 or UTF-16 text')
                continue
            if re.search(r'(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',text):
                errors.append(f'Possible credential: {rel}')
    return errors

def main():
    check()
    errors=scan_credentials(); python_files=0; files=0; guides=0
    for p in (ROOT/'code').rglob('*'):
        if not p.is_file() or p.name=='.env': continue
        files+=1
        rel=p.relative_to(ROOT)
        if p.name.startswith('.env') and p.name not in {'.env.example','.env.sample'}:
            errors.append(f'Private config: {rel}')
        try:text=p.read_text(encoding='utf-8')
        except UnicodeDecodeError:continue
        if p.suffix=='.py' and not set(rel.parts)&SKIP:
            python_files+=1
            try:ast.parse(text,filename=str(rel))
            except SyntaxError as error: errors.append(f'{rel}:{error.lineno}: {error.msg}')
        if (p.suffix=='.md' and not set(rel.parts)&GUIDE_SKIP
                and 'code/chapter08/shared/training/' not in rel.as_posix()):
            guides+=1
            text=re.sub(r'^```[^\n]*\n.*?^```[^\n]*$','',text,flags=re.M|re.S)
            for link in re.findall(r'!?\[[^\]\n]*\]\(([^)\n]+)\)',text):
                u=urlsplit(link)
                if u.scheme or u.netloc or not u.path:continue
                if not (p.parent/unquote(u.path)).resolve().exists():errors.append(f'Missing link: {rel}: {link}')
    print(json.dumps({'code_files':files,'python_files_checked':python_files,'reader_guides_checked':guides,'errors':errors},ensure_ascii=False,indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
