"""Zip full capture dumps (jig1+jig2) for boot, cup, endcap into 3 zip files."""
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.join(HERE, "captures")

OBJECTS = {
    "boot": [("jig1", "boot_jig1"), ("jig2", "boot_jig2")],
    "cup": [("jig1", "cup_jig1"), ("jig2", "cup_jig2")],
    "endcap": [("jig1", "endcap_jig1"), ("jig2", "endcap_jig2")],
}

OUT_DIR = os.path.join(HERE, "exports_zip")
os.makedirs(OUT_DIR, exist_ok=True)


def zip_object(name, parts):
    out_path = os.path.join(OUT_DIR, f"{name}.zip")
    tmp_path = out_path + ".tmp"
    t0 = time.time()
    file_count = 0
    total_raw = 0
    with zipfile.ZipFile(tmp_path, "w", allowZip64=True) as zf:
        for jig_label, folder in parts:
            src_root = os.path.join(CAPTURES, folder)
            if not os.path.isdir(src_root):
                print(f"[{name}] WARNING missing folder {src_root}", flush=True)
                continue
            for dirpath, _dirnames, filenames in os.walk(src_root):
                for fn in filenames:
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, src_root)
                    arcname = os.path.join(name, jig_label, rel)
                    size = os.path.getsize(full)
                    total_raw += size
                    ctype = zipfile.ZIP_STORED if fn.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                    zf.write(full, arcname=arcname, compress_type=ctype,
                             compresslevel=1 if ctype == zipfile.ZIP_DEFLATED else None)
                    file_count += 1
                    if file_count % 2000 == 0:
                        elapsed = time.time() - t0
                        print(f"[{name}] {file_count} files, "
                              f"{total_raw / 1e9:.2f} GB raw so far, {elapsed:.0f}s elapsed",
                              flush=True)
    os.replace(tmp_path, out_path)
    elapsed = time.time() - t0
    comp_size = os.path.getsize(out_path)
    print(f"[{name}] DONE files={file_count} raw={total_raw/1e9:.2f}GB "
          f"zip={comp_size/1e9:.2f}GB elapsed={elapsed:.0f}s -> {out_path}", flush=True)
    return out_path


def main():
    targets = sys.argv[1:] or list(OBJECTS.keys())
    for name in targets:
        zip_object(name, OBJECTS[name])
    print("ALL ZIPS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
