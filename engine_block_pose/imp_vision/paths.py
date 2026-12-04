"""Where the vision service finds its own files and the data folder."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
DEFAULT_CONFIG = PACKAGE_DIR / "assets" / "engine.json"

# The data folder: IMP_DATA_ROOT, else data/ next to services/ in the workspace. It is the only place object, library
# and model files are read from (resolve_data_path); nothing falls back to the workspace, the current directory or
# another root.
DATA_ROOT = Path(os.environ.get("IMP_DATA_ROOT") or REPO_ROOT.parents[1] / "data")
MODELS_DIR = DATA_ROOT / "models"

# Older requests name library files by an absolute path in some other data folder (".../data/library/...",
# ".../data/applications/<sid>/objects/<oid>/..."); the part after "data/" names the same item in the configured root.
_LEGACY_MARKERS = ("/data/library/", "/data/applications/")


def cache_dir(*parts: str) -> Path:
    """Vision's writable cache folder (trained models, converted meshes), never inside the data root: the library is read-only to a service
    (finding K5 / r3-vision-3). IMP_VISION_CACHE_DIR, else $XDG_CACHE_HOME/imp-vision, else $HOME/.cache/imp-vision (a supervised service's HOME is
    its writable state folder). Entries are content-addressed by the caller (a digest of the source file and its preparation), so one folder serves
    every object and version."""
    raw = os.environ.get("IMP_VISION_CACHE_DIR") or ""
    if raw.strip():
        base = Path(os.path.expanduser(raw.strip()))
    elif (os.environ.get("XDG_CACHE_HOME") or "").strip():
        base = Path(os.environ["XDG_CACHE_HOME"].strip()) / "imp-vision"
    else:
        base = Path(os.path.expanduser("~")) / ".cache" / "imp-vision"
    return Path(os.path.abspath(base.joinpath(*parts)))


class DataPathError(FileNotFoundError):
    """A data file a request named is not inside the configured data root (fail closed, never another folder)."""

    def __init__(self, code: str, raw: object, root: Path):
        self.code = code
        self.raw = str(raw)
        self.root = root
        super().__init__(f"{code}: {self.raw!r} not found under the configured data root {root}")


def data_root() -> Path:
    """The configured data root, as a lexical absolute path (symlinks inside it are kept, not followed)."""
    return Path(os.path.abspath(DATA_ROOT))


def _clean(raw: object) -> str:
    value = str(raw or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    return value.replace("\\", "/")


def _remap_application_object(rel: str) -> str:
    """Historical object paths map to the explicit migrated 1.0.0, never to latest."""
    parts = rel.split("/")
    if len(parts) >= 4 and parts[0] == "applications" and parts[2] == "objects":
        parts = ["library", "objects", *parts[3:]]
    if len(parts) >= 3 and parts[0] == "library" and parts[1] in ("objects", "typed_objects"):
        return "/".join(["library", "object", parts[2], "1.0.0", *parts[3:]])
    return "/".join(parts)


def _inside(root: Path, path: Path) -> bool:
    return os.path.commonpath([str(root), str(path)]) == str(root)


def resolve_data_path(
    raw: object,
    *,
    code: str,
    base: Path | None = None,
    must_exist: bool = True,
    root: Path | None = None,
) -> Path:
    """The file or folder `raw` names inside the configured data root.

    - absolute inside the root: used as is;
    - absolute elsewhere with a ".../data/library/" or ".../data/applications/" segment: the same item in the root;
    - relative ("library/...", "data/library/...", "models/...", or a name relative to `base`, e.g. an object folder
      inside the root): tried against the root, then against `base`.

    Every candidate must stay inside the root (".." cannot leave it). Raises DataPathError(code) when nothing inside
    the root names an existing path (or, with must_exist=False, when the path would lie outside the root).
    """
    root = Path(os.path.abspath(root)) if root is not None else data_root()
    text = _clean(raw)
    if not text:
        raise DataPathError(code, raw, root)
    candidates: list[Path] = []
    path = Path(os.path.expanduser(text))
    if path.is_absolute():
        normalized = Path(os.path.normpath(path))
        if _inside(root, normalized):
            candidates.append(root / _remap_application_object(normalized.relative_to(root).as_posix()))
        else:
            for marker in _LEGACY_MARKERS:
                index = text.find(marker)
                if index >= 0:
                    candidates.append(root / _remap_application_object(text[index + len("/data/"):]))
                    break
    else:
        rel = text[len("data/"):] if text.startswith("data/") else text
        rel = _remap_application_object(rel)
        candidates.append(root / rel)
        if base is not None:
            candidates.append(Path(os.path.abspath(base)) / text)
    inside = [Path(os.path.normpath(c)) for c in candidates]
    inside = [c for c in inside if _inside(root, c)]
    for candidate in inside:
        if candidate.exists():
            return candidate
    if not must_exist and inside:
        return inside[0]
    raise DataPathError(code, raw, root)


def data_output_path(raw: object) -> Path:
    """Where the service writes a debug/timing output: an absolute path as given (e.g. the run folder the caller
    chose), a relative one under the configured data root (never the current directory or the workspace)."""
    text = _clean(raw)
    if not text:
        raise ValueError("vision_output_path_empty")
    path = Path(os.path.expanduser(text))
    if path.is_absolute():
        return path
    return data_root() / (text[len("data/"):] if text.startswith("data/") else text)
