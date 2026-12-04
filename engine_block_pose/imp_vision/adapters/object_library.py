"""Versioned object source paths. Legacy ids mean the explicit migrated 1.0.0, never latest."""
import re
from pathlib import Path

_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
_VERSION = re.compile(r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')
MIGRATED_VERSION = '1.0.0'


def object_name(folder: Path) -> str:
    """Asset stem of a version member folder; ordinary external folders retain their name."""
    folder = Path(folder)
    if _VERSION.fullmatch(folder.name) and folder.parent.parent.name == 'object' and folder.with_name(f'{folder.name}.json').is_file():
        return folder.parent.name
    return folder.name


def object_folder(root: Path, item: str, version: str = MIGRATED_VERSION) -> Path:
    if not isinstance(item, str) or not _ID.fullmatch(item) or item in ('.', '..') or not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError('invalid object library id/version')
    root = Path(root)
    document = root / 'library' / 'object' / item / f'{version}.json'
    folder = document.with_suffix('')
    if not document.is_file() or not folder.is_dir():
        raise FileNotFoundError(f'object {item}@{version} is absent')
    if document.is_symlink() or any(p.is_symlink() for p in [folder, folder.parent, folder.parent.parent]):
        raise ValueError('object library symlink refused')
    return folder
