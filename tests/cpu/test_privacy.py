"""No tracked file names a particular machine, account or person's folders.

Every file git tracks is scanned (code, docstrings, comments, shell scripts, docs, configuration):
  - general patterns: an IPv4 address, an absolute home or mount path, an e-mail address or user@host.domain, and a
    home-relative path into a conda or software install;
  - identifiers of the authors' own machines, folders and former accounts. These are stored as SHA-256 digests of the
    lower-cased word, so that this file does not itself contain them; a word of the scanned text (or a part of it between
    underscores) matches if its digest is in the set.
"""
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

GENERAL = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"                       # IPv4 address
    r"|/home/|/mnt/|/media/|/Users/|[A-Za-z]:\\Users\\"   # absolute home or mount path
    r"|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+"                    # e-mail address or user@host.domain
    r"|~/(?:anaconda3|miniconda3|miniforge3|software)/"   # home-relative install path
)

PRIVATE = {
    "cd16a2d9bb256dfbb5456c3e49613d20f13ec509b344bd2da1475551969d018b",
    "551cf2915d97ad17cd6c7a910174f70b10859d99891a501c14110e4d019f5bf9",
    "1bc0232b6f75645030ea7fdd7f7fd795efe3daeabafcbd191bcdd11a908b9d50",
    "2246b3c7b1aebc865e43314e2c347d35a6ed595201b3d3bb96db501812e2a715",
    "e80bbd3fa422f40feaf928d975ce6dd4f6beb27249c7491bc0b812cd6323f1a9",
    "b688510bd10157dbb084c8af3b3f02a5ce8f776d0235f55cb184a10c6f48d549",
    "5479300746384c57e7194f796db7bce3c425664470cb72e45527f96a8c1b087f",
}
WORD = re.compile(r"[A-Za-z0-9_]+")


def sha(word):
    return hashlib.sha256(word.encode()).hexdigest()


def words(line):
    """Each word, and each part of a word between underscores, lower-cased."""
    for w in WORD.findall(line):
        w = w.lower()
        yield w
        if "_" in w:
            yield from (p for p in w.split("_") if p)


def line_hits(line, private=PRIVATE):
    """What in one line is not allowed: the matched general pattern, and/or 'a private identifier'."""
    hits = []
    m = GENERAL.search(line)
    if m:
        hits.append(repr(m.group(0)))
    if any(sha(w) in private for w in words(line)):
        hits.append("a private identifier")
    return hits


def tracked_files():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / f for f in out.decode().split("\0") if f]


def test_no_private_strings_in_tracked_files():
    hits = []
    for p in tracked_files():
        if not p.is_file() or p == Path(__file__).resolve():   # this file holds the patterns and generic examples only
            continue
        text = p.read_bytes().decode("utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            hits += [f"{p.relative_to(ROOT)}:{i}: {h}" for h in line_hits(line)]
    assert not hits, "\n".join(hits)


def test_the_check_catches_each_kind():
    """Negative control: each kind is caught; ordinary numbers, decorators and placeholders are not."""
    for line in ["ssh someone@192.168.0.1", "cd /home/someone", "x = '/mnt/disk/data'", "mail a.b@example.org",
                 "PATH=~/miniconda3/envs/x/bin"]:
        assert line_hits(line), line
    planted = {sha("plantedname")}
    assert line_hits("cd runs/PlantedName_local/x", private=planted) == ["a private identifier"]
    assert not line_hits("cd runs/planted_names/x", private=planted)
    assert not line_hits("FSC 0.143 at shell 20.05; numpy 1.26; @pytest.mark.gpu; relion_host = user@host")
