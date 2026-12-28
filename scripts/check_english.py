"""Check first-party text for untranslated CJK characters; ignore generated user data."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r'[\u3400-\u9fff\uf900-\ufaff\uff01-\uff60\u3000-\u303f]')
SKIP = {'.git', '.venv', '.test-venv', 'node_modules', 'dist', 'data', 'models',
        'logs', 'artifacts', '.tools', '__pycache__', '.pytest_cache'}
ALLOW_NON_ENGLISH = {'README_zh.md'}
TEXT = {'.py', '.ps1', '.sh', '.md', '.txt', '.ts', '.tsx', '.css', '.html',
        '.json', '.lock', '.yml', '.yaml', '.toml', '.ini', '.cfg', '.service'}

def source_files():
    if (ROOT / '.git').is_dir():
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).decode().split('\0')
        return [ROOT / name for name in names if name and (ROOT / name).is_file()]
    return [p for p in ROOT.rglob('*') if p.is_file() and not set(p.relative_to(ROOT).parts) & SKIP]

def main():
    checked, failures = 0, []
    for path in source_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOW_NON_ENGLISH:
            continue
        if path.suffix not in TEXT and path.name not in {'LICENSE', '.gitignore', '.gitattributes'}:
            continue
        checked += 1
        for line, text in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
            candidate = text.replace('[\u7b80\u4f53\u4e2d\u6587](README_zh.md)', '') if rel == 'README.md' else text
            if PATTERN.search(candidate):
                failures.append(f'{path.relative_to(ROOT)}:{line}: untranslated text')
    if failures:
        print('\n'.join(failures))
        raise SystemExit(1)
    print(f'English-only source check passed ({checked} files).')

if __name__ == '__main__':
    main()
