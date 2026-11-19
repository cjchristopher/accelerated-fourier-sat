"""Check every installed file against the SHA-256 in its package's RECORD. Stdlib only.

Reads files normally (no mmap), so it cannot itself hit the bus error. Usage:
    python verify_env.py            # all packages
    python verify_env.py numpy      # just these
"""
import base64, hashlib, sys
import importlib.metadata as md

wanted = set(sys.argv[1:])
n_files = n_bad = 0
for dist in md.distributions():
    name = dist.metadata["Name"]
    if wanted and name not in wanted:
        continue
    for f in dist.files or ():
        if not f.hash:
            continue  # RECORD itself, .pyc, etc. carry no hash
        path = f.locate()
        n_files += 1
        try:
            h = hashlib.new(f.hash.mode)
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        except OSError as e:
            n_bad += 1
            print(f"{name}: {f}  UNREADABLE ({e.strerror})")
            continue
        digest = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()
        if digest != f.hash.value:
            n_bad += 1
            print(f"{name}: {f}  HASH MISMATCH (size {path.stat().st_size}, recorded {f.size})")
print(f"checked {n_files} files, {n_bad} bad")
