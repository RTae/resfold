"""Add ColabFold MMseqs2 MSAs to AlphaFold 3 fold inputs, so both programs read the same MSA files.

StreamFold and official AF3 share the same MSA files, recorded by hash, with no templates.

**The search.** The script calls the public ColabFold MMseqs2 API with the requests of ColabFold's
own client (``colabfold/colabfold.py`` ``run_mmseqs2`` and ``colabfold/batch.py``
``get_msa_and_templates``, sokrypton/ColabFold ``efbf31c``, MIT license). It sends the unique
protein sequences of a target in one ``POST ticket/msa`` with mode ``env`` (UniRef30 and the
environmental databases, ColabFold's default ``mmseqs2_uniref_env``). A target with two or more
unique protein sequences also gets one ``POST ticket/pair`` with mode ``pairgreedy`` (ColabFold's
default pairing). Each request is polled with ``GET ticket/<id>`` every 5 to 10 s, as ColabFold
does, and its ``GET result/download/<id>`` tar file is kept in the cache. The client sends one
request at a time, at least 1 s apart, and a cache lock stops a second process. It backs off on
network errors, HTTP 429 and 5xx, and the API statuses ``RATELIMIT``, ``UNKNOWN`` and
``MAINTENANCE``. The cache key is the sha256 of the sorted set of unique sequences, one folder per
endpoint and mode, so a rerun sends no request for a set it has already searched.

**Protein chains** get three fields. ``templates`` is ``[]``.

* ``unpairedMsa``: the chain's rows of ``uniref.a3m`` and then of
  ``bfd.mgnify30.metaeuk30.smag30.a3m``, in the order ColabFold joins them. The query is the first
  row. Rows that repeat an earlier row, lower-case insertions ignored, are removed. ColabFold's
  AlphaFold 2 features and AF3's own pipeline both remove them, but AF3 keeps a user MSA as given
  (``benchmarks-models/alphafold3/src/alphafold3/model/features.py:505-519``).
* ``pairedMsa``: the chain's rows of ``pair.a3m``. ColabFold pairs row i of every chain
  (``colabfold/input.py`` ``pair_sequences``). Official AF3 instead pairs ``pairedMsa`` rows by the
  UniProt species ID that it reads from each header (``data/msa_features.py:175-211``,
  ``model/msa_pairing.py:87-216``). ColabFold's headers hold no such ID, so AF3 would keep only the
  query row. Each row therefore gets the header prefix ``tr|CF<row>|CF<row>_<S>``, with ``S`` the
  row number in base 36, and then a tab and the original header. Each species then occurs once in
  every chain, so AF3 pairs row i with row i. AF3 ranks the paired rows by the product of their row
  numbers (``msa_pairing.py:180``), which keeps ColabFold's order. Past 9 protein chains that
  float32 product can overflow for late rows, and AF3 may then reorder them. Each row stays paired.
  A target with one unique protein sequence gets ``""``, since AF3 pairs heteromers only
  (``model/features.py:448``).

**RNA chains** get an ``unpairedMsa`` that holds the query alone. ColabFold's server has no
nucleic-acid databases. The metadata file says so. **DNA chains** take no MSA in AF3 and are kept
as given, as are ligands and every other field. An existing ``unpairedMsa[Path]``,
``pairedMsa[Path]`` or ``templates`` field is replaced, and the metadata file lists it.

**Outputs**, for an input ``<stem>.json``::

    OUT/<stem>.json                    the fold input with the MSAs inline
    OUT/msas/<stem>/<ids>.<kind>.a3m   each MSA of each chain entry, the same text as in the JSON
    OUT/<stem>.msa.json                depths, requests, notes and sha256 of every file; written last
    OUT/manifest.csv                   one row per a3m file with its sha256, rebuilt after each target
    CACHE/<endpoint>-<mode>/<sha256>/  request.json, ticket.json, result.tar.gz
    CACHE/requests.jsonl               one line per HTTP request: time, path, code, status, seconds

Requirements, commands and output checks are in README.md. The exit code is 1 when any
target failed; successful targets are still written.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import errno
import fcntl
import hashlib
import http.client
import io
import json
import os
import random
import sys
import tarfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "1"
DEFAULT_HOST = "https://api.colabfold.com"
USER_AGENT = (f"streamfold-bench-v2-colabfold-msa/{VERSION} "
              "(StreamFold benchmark v2; https://github.com/RTae/boltz-cp)")
FIRST_M = 101  # ColabFold numbers the queries of one request from 101 (colabfold.py, submit)
UNIREF_A3M = "uniref.a3m"
ENV_A3M = "bfd.mgnify30.metaeuk30.smag30.a3m"
PAIR_A3M = "pair.a3m"
AF3_MAX_PAIRED_ROWS = 8192  # half of the 16384-row MSA crop (model/features.py:549, pipeline.py:146)
WAITING = ("UNKNOWN", "RUNNING", "PENDING")  # ColabFold polls while the ticket has one of these
RESUBMIT = ("RATELIMIT", "UNKNOWN", "MAINTENANCE")  # ColabFold submits again after these
BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DROP_INSERTIONS = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")
MSA_FIELDS = ("unpairedMsa", "unpairedMsaPath", "pairedMsa", "pairedMsaPath", "templates")
MANIFEST_COLUMNS = ("target", "chain_ids", "molecule", "msa_kind", "source", "rows", "rows_with_hit",
                    "sha256", "bytes", "path", "output_json", "output_json_sha256", "input_json",
                    "input_json_sha256", "cache_key", "created_utc")


class ApiError(RuntimeError):
    """The server refused a request, or answered with something the client cannot use."""


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def base36(n: int) -> str:
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = BASE36[r] + out
        if not n:
            return out


def sequence_set_key(sequences: list[str]) -> str:
    """sha256 of the sorted set of unique sequences, one per line."""
    return sha256_bytes("".join(f"{s}\n" for s in sorted(set(sequences))).encode())


# ---------------------------------------------------------------------------------------------
# The ColabFold MMseqs2 API
# ---------------------------------------------------------------------------------------------

@dataclass
class SearchResult:
    """The a3m files of one finished request, and how the request went."""

    endpoint: str
    mode: str
    key: str
    sequences: list[str]  # in the order of the M numbers, from FIRST_M
    files: dict[str, str]
    record: dict = field(default_factory=dict)

    def m_of(self, sequence: str) -> int:
        return FIRST_M + self.sequences.index(sequence)


class ColabFoldClient:
    """One request at a time to the ColabFold MMseqs2 API, with a result cache on disk."""

    def __init__(self, host: str, user_agent: str, cache_dir: Path, *, max_wait: float,
                 min_interval: float = 1.0, max_attempts: int = 8, verbose: bool = True):
        self.host = host.rstrip("/")
        self.user_agent = user_agent
        self.cache_dir = cache_dir
        self.max_wait = max_wait
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.verbose = verbose
        self._last_request = 0.0
        self._lock_handle = None

    # -- politeness and logging ---------------------------------------------------------------

    def lock(self) -> None:
        """Hold the cache lock for the life of the process, so two clients never run at once."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        handle = open(self.cache_dir / "client.lock", "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES):
                raise SystemExit(f"another colabfold_msa.py holds {self.cache_dir}/client.lock. "
                                 "The server gets one client at a time.") from exc
            raise
        handle.write(f"pid {os.getpid()} since {utc_now()}\n")
        handle.flush()
        self._lock_handle = handle

    def say(self, text: str) -> None:
        if self.verbose:
            print(f"  [{time.strftime('%H:%M:%S')}] {text}", flush=True)

    def _log(self, entry: dict) -> None:
        with open(self.cache_dir / "requests.jsonl", "a") as handle:
            handle.write(json.dumps(entry) + "\n")

    def _pace(self) -> None:
        wait = self._last_request + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    @staticmethod
    def _backoff(attempt: int, base: float, cap: float) -> float:
        return min(cap, base * 2 ** attempt) + random.uniform(0, base)

    def _http(self, method: str, path: str, form: dict | None = None, timeout: float = 60.0,
              attempts: int | None = None) -> tuple[int, bytes]:
        """One HTTP exchange. Retries network errors, HTTP 429 and 5xx with exponential backoff."""
        url = f"{self.host}/{path}"
        parts = urllib.parse.urlsplit(url)
        connection_class = (http.client.HTTPSConnection if parts.scheme == "https"
                            else http.client.HTTPConnection)
        headers = {"User-Agent": self.user_agent}
        data = None
        if form is not None:
            data = urllib.parse.urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        attempts = attempts or self.max_attempts
        for attempt in range(attempts):
            self._pace()
            started = time.monotonic()
            entry = {"utc": utc_now(), "method": method, "path": path, "attempt": attempt + 1}
            # http.client, not urllib: urllib always sends "Connection: close", and with it the
            # server cut most downloads short (IncompleteRead). Without it they arrived whole.
            connection = connection_class(parts.netloc, timeout=timeout)
            try:
                connection.request(method, parts.path, body=data, headers=headers)
                response = connection.getresponse()
                code, body = response.status, response.read()
            except (http.client.HTTPException, OSError) as exc:
                entry.update(seconds=round(time.monotonic() - started, 3), error=repr(exc)[:300])
                self._log(entry)
                delay = self._backoff(attempt, 5.0, 300.0)
                self.say(f"{method} {path}: {exc!r:.120}; retry in {delay:.0f} s")
                time.sleep(delay)
                continue
            finally:
                connection.close()
            entry.update(seconds=round(time.monotonic() - started, 3), code=code, bytes=len(body))
            if path.startswith("ticket"):
                entry["status"] = _peek_status(body)
            self._log(entry)
            if code == 429 or code >= 500:
                delay = self._backoff(attempt, 10.0, 600.0)
                self.say(f"{method} {path}: HTTP {code}; retry in {delay:.0f} s")
                time.sleep(delay)
                continue
            return code, body
        raise ApiError(f"{method} {url} failed {attempts} times")

    def _json(self, method: str, path: str, form: dict | None = None) -> dict:
        code, body = self._http(method, path, form, timeout=60.0)
        try:
            out = json.loads(body)
        except ValueError:
            raise ApiError(f"{method} {path}: HTTP {code}, not JSON: {body[:300]!r}") from None
        if not isinstance(out, dict) or "status" not in out:
            raise ApiError(f"{method} {path}: HTTP {code}, no status: {out!r:.300}")
        return out

    # -- one search ---------------------------------------------------------------------------

    def _submit(self, endpoint: str, query: str, mode: str) -> dict:
        """ColabFold's submit loop: send again while the server answers RATELIMIT, UNKNOWN or MAINTENANCE."""
        started, attempt = time.monotonic(), 0
        while True:
            out = self._json("POST", endpoint, {"q": query, "mode": mode})
            status = out["status"]
            if status not in RESUBMIT:
                break
            if time.monotonic() - started > self.max_wait:
                raise ApiError(f"{endpoint}: status {status} for {self.max_wait:.0f} s; try later")
            delay = self._backoff(attempt, 10.0, 600.0)
            attempt += 1
            self.say(f"{endpoint}: status {status}; submit again in {delay:.0f} s")
            time.sleep(delay)
        if status == "ERROR":
            raise ApiError(f"{endpoint}: status ERROR on submission ({out}). ColabFold reads this as "
                           "an invalid sequence")
        if "id" not in out:
            raise ApiError(f"{endpoint}: status {status} and no ticket id: {out}")
        return out

    def _wait(self, ticket: str, out: dict, history: list) -> None:
        """ColabFold's poll loop: every 5 to 10 s while the ticket is UNKNOWN, RUNNING or PENDING."""
        started, attempt = time.monotonic(), 0
        while out["status"] in WAITING or out["status"] == "RATELIMIT":
            if time.monotonic() - started > self.max_wait:
                raise ApiError(f"ticket {ticket}: still {out['status']} after {self.max_wait:.0f} s")
            if out["status"] == "RATELIMIT":
                delay = self._backoff(attempt, 10.0, 600.0)
                attempt += 1
            else:
                delay = 5 + random.uniform(0, 5)
            time.sleep(delay)
            out = self._json("GET", f"ticket/{ticket}")
            if not history or history[-1][1] != out["status"]:
                history.append([utc_now(), out["status"]])
                self.say(f"ticket {ticket}: {out['status']}")
        if out["status"] != "COMPLETE":
            raise ApiError(f"ticket {ticket}: status {out['status']} ({out})")

    def search(self, endpoint: str, mode: str, sequences: list[str], expect: tuple[str, ...]) -> SearchResult:
        """The a3m files of one request, from the cache or from the server."""
        unique = sorted(set(sequences))
        key = sequence_set_key(unique)
        folder = self.cache_dir / f"{endpoint.replace('/', '-')}-{mode}" / key
        tar_path = folder / "result.tar.gz"
        request_path, ticket_path = folder / "request.json", folder / "ticket.json"
        query = "".join(f">{FIRST_M + n}\n{s}\n" for n, s in enumerate(unique))
        if tar_path.exists():
            try:
                files = read_result(tar_path.read_bytes(), expect)
            except ApiError as exc:
                self.say(f"cached {tar_path} is unusable ({exc}); searching again")
            else:
                record = json.loads(ticket_path.read_text()) if ticket_path.exists() else {}
                return SearchResult(endpoint, mode, key, unique, files, dict(record, cache_hit=True))
        if not request_path.exists():
            write_atomic(request_path, json.dumps({
                "host": self.host, "endpoint": endpoint, "mode": mode, "key": key,
                "sequences": {str(FIRST_M + n): s for n, s in enumerate(unique)},
                "user_agent": self.user_agent, "created_utc": utc_now()}, indent=2).encode())

        record = json.loads(ticket_path.read_text()) if ticket_path.exists() else {}
        out = None
        if record.get("id") and not tar_path.exists():
            # A ticket from an interrupted run: poll it once rather than submit the search again.
            out = self._json("GET", f"ticket/{record['id']}")
            if out["status"] in ("PENDING", "RUNNING", "COMPLETE"):
                self.say(f"{endpoint} {mode}: resuming ticket {record['id']} ({out['status']})")
                record["history"].append([utc_now(), f"resumed {out['status']}"])
            else:
                self.say(f"{endpoint} {mode}: old ticket {record['id']} is {out['status']}; submitting again")
                out = None
        if out is None:
            self.say(f"{endpoint} {mode}: submitting {len(unique)} sequence(s), "
                     f"{sum(map(len, unique))} residues")
            submitted = time.monotonic()
            out = self._submit(endpoint, query, mode)
            record = {"id": out["id"], "host": self.host, "endpoint": endpoint, "mode": mode,
                      "key": key, "submitted_utc": utc_now(),
                      "history": [[utc_now(), out["status"]]]}
            write_atomic(ticket_path, json.dumps(record, indent=2).encode())
            self.say(f"ticket {out['id']}: {out['status']}")
        else:
            submitted = time.monotonic()
        self._wait(record["id"], out, record["history"])
        record["completed_utc"] = utc_now()
        record["wait_seconds_this_run"] = round(time.monotonic() - submitted, 1)
        started = time.monotonic()
        # The server can still cut a download short (http.client.IncompleteRead) and ignores Range
        # requests, so a download gets more whole attempts than the other requests.
        code, body = self._http("GET", f"result/download/{record['id']}", timeout=300.0, attempts=16)
        if code != 200:
            raise ApiError(f"download of ticket {record['id']}: HTTP {code}: {body[:300]!r}")
        files = read_result(body, expect)  # before the cache keeps it
        record.update(download_seconds=round(time.monotonic() - started, 1), download_bytes=len(body),
                      result_sha256=sha256_bytes(body))
        write_atomic(tar_path, body)
        write_atomic(ticket_path, json.dumps(record, indent=2).encode())
        self.say(f"ticket {record['id']}: {len(body) / 2**20:.1f} MiB in {record['download_seconds']} s")
        return SearchResult(endpoint, mode, key, unique, files, dict(record, cache_hit=False))


def _peek_status(body: bytes) -> str | None:
    try:
        out = json.loads(body)
    except ValueError:
        return None
    return out.get("status") if isinstance(out, dict) else None


def read_result(blob: bytes, expect: tuple[str, ...]) -> dict[str, str]:
    """``{file name: text}`` of the a3m files in a result tar. Reads members; never extracts to disk."""
    files = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for member in tar.getmembers():
                name = os.path.basename(member.name)
                if member.isfile() and name in expect:
                    files[name] = tar.extractfile(member).read().decode()
    except (tarfile.TarError, OSError, EOFError, UnicodeDecodeError) as exc:
        raise ApiError(f"result is not a readable tar.gz: {exc}") from None
    missing = [name for name in expect if name not in files]
    if missing:
        raise ApiError(f"result lacks {missing}")
    return files


# ---------------------------------------------------------------------------------------------
# a3m handling
# ---------------------------------------------------------------------------------------------

def split_blocks(text: str) -> dict[int, list[tuple[str, str]]]:
    """``{M: [(header, sequence), ...]}`` of one result file.

    ColabFold's gather loop (``run_mmseqs2``): a NUL byte opens a new block, and the first header
    of a block names its query number M.
    """
    lines_by_m: dict[int, list[str]] = {}
    m, new_block = None, True
    for line in text.split("\n"):
        if "\x00" in line:
            line = line.replace("\x00", "")
            new_block = True
        if line.startswith(">") and new_block:
            m = int(line[1:].split()[0])
            new_block = False
            lines_by_m.setdefault(m, [])
        if m is None:
            if line.strip():
                raise ValueError(f"text before the first block header: {line[:80]!r}")
            continue
        lines_by_m[m].append(line)
    return {k: parse_fasta(v) for k, v in lines_by_m.items()}


def parse_fasta(lines: list[str]) -> list[tuple[str, str]]:
    records, header, chunks = [], None, []
    for line in lines:
        line = line.rstrip("\r")
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:], []
        elif line.strip():
            if header is None:
                raise ValueError(f"sequence line before any header: {line[:80]!r}")
            chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def check_rows(records: list[tuple[str, str]], query: str, what: str) -> None:
    """AF3's rules for a user MSA (``benchmarks-models/alphafold3/docs/input.md:492-500``): the first row is the
    query, and every row has the query's length once its insertions are removed."""
    if not records:
        raise ValueError(f"{what}: no rows")
    if records[0][1] != query:
        raise ValueError(f"{what}: the first row is not the query: {records[0][1][:60]}...")
    for n, (header, seq) in enumerate(records):
        aligned = seq.translate(DROP_INSERTIONS)
        if len(aligned) != len(query):
            raise ValueError(f"{what}: row {n} ({header[:60]}) has {len(aligned)} aligned columns, "
                             f"the query {len(query)}")


def has_hit(seq: str) -> bool:
    return any(c != "-" for c in seq.translate(DROP_INSERTIONS))


def to_a3m(records: list[tuple[str, str]]) -> str:
    return "".join(f">{h}\n{s}\n" for h, s in records)


def unpaired_a3m(result: SearchResult, query: str, use_env: bool) -> tuple[str, dict]:
    m = result.m_of(query)
    names = (UNIREF_A3M, ENV_A3M) if use_env else (UNIREF_A3M,)
    records, per_file = [], {}
    for name in names:
        blocks = split_blocks(result.files[name])
        if m not in blocks:
            raise ValueError(f"{name} has no block {m} for this sequence")
        check_rows(blocks[m], query, f"{name} block {m}")
        per_file[name] = len(blocks[m])
        records.extend(blocks[m])
    seen, kept = set(), []
    for header, seq in records:
        aligned = seq.translate(DROP_INSERTIONS)
        if aligned in seen:
            continue
        seen.add(aligned)
        kept.append((header, seq))
    kept[0] = ("query", kept[0][1])
    stats = {"rows_per_file": per_file, "rows_joined": len(records), "rows": len(kept),
             "rows_with_hit": sum(has_hit(s) for _, s in kept[1:])}
    return to_a3m(kept), stats


def paired_a3m(result: SearchResult, query: str) -> tuple[str, dict]:
    blocks = split_blocks(result.files[PAIR_A3M])
    m = result.m_of(query)
    if m not in blocks:
        raise ValueError(f"{PAIR_A3M} has no block {m} for this sequence")
    depths = {k: len(v) for k, v in blocks.items()}
    if len(set(depths.values())) != 1:
        raise ValueError(f"{PAIR_A3M} blocks differ in depth {depths}; ColabFold pairs row i of every "
                         "block, so they must match")
    rows = blocks[m]
    check_rows(rows, query, f"{PAIR_A3M} block {m}")
    tagged = [("query", rows[0][1])]
    for n, (header, seq) in enumerate(rows[1:], start=1):
        accession = f"CF{n:08d}"
        tagged.append((f"tr|{accession}|{accession}_{base36(n)}\t{header}", seq))
    if len(base36(len(rows))) > 5:
        raise ValueError(f"{len(rows)} paired rows need a species ID longer than AF3's 5 characters")
    stats = {"rows": len(tagged), "rows_with_hit": sum(has_hit(s) for _, s in tagged[1:])}
    return to_a3m(tagged), stats


# ---------------------------------------------------------------------------------------------
# Fold inputs
# ---------------------------------------------------------------------------------------------

def chain_ids(entry: dict) -> list[str]:
    ids = entry.get("id")
    return [ids] if isinstance(ids, str) else list(ids or [])


def add_msas(in_path: Path, out_dir: Path, client: ColabFoldClient, args) -> dict:
    """Write the fold input with ColabFold MSAs, its a3m files and its metadata. Returns the metadata."""
    raw = in_path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("dialect") != "alphafold3":
        raise ValueError("not an AF3-dialect fold input (a JSON object with dialect 'alphafold3')")
    stem = in_path.stem
    entries = data.get("sequences") or []
    proteins = [(n, e["protein"]) for n, e in enumerate(entries) if "protein" in e]
    unique = sorted({p["sequence"] for _, p in proteins})
    started = time.monotonic()

    unpaired = paired = None
    requests = []
    if unique:
        unpaired = client.search("ticket/msa", args.msa_mode, unique,
                                 (UNIREF_A3M, ENV_A3M) if args.use_env else (UNIREF_A3M,))
        requests.append(unpaired)
    if len(unique) > 1 and not args.no_pairing:
        paired = client.search("ticket/pair", args.pair_mode, unique, (PAIR_A3M,))
        requests.append(paired)

    msa_dir = out_dir / "msas" / stem
    chains, notes, replaced, cropped = [], [], [], set()
    by_sequence: dict[str, tuple] = {}
    for n, entry in enumerate(entries):
        kind = next(iter(entry))
        body = entry[kind]
        ids = chain_ids(body)
        label = "_".join(ids) or f"entry{n}"
        info = {"ids": ids, "molecule": kind}
        if kind == "protein":
            seq = body["sequence"]
            if seq not in by_sequence:
                un_text, un_stats = unpaired_a3m(unpaired, seq, args.use_env)
                pa_text, pa_stats = paired_a3m(paired, seq) if paired else ("", None)
                by_sequence[seq] = (un_text, un_stats, pa_text, pa_stats)
            un_text, un_stats, pa_text, pa_stats = by_sequence[seq]
            replaced += [f"{label}.{k}" for k in MSA_FIELDS if body.get(k) not in (None, [], "")]
            new = {k: v for k, v in body.items() if k not in MSA_FIELDS}
            new.update(unpairedMsa=un_text, pairedMsa=pa_text, templates=[])
            entry[kind] = new
            files = {"unpaired": write_a3m(msa_dir / f"{label}.unpaired.a3m", un_text,
                                          f"colabfold {unpaired.endpoint} {unpaired.mode}", unpaired.key)}
            if paired:
                files["paired"] = write_a3m(msa_dir / f"{label}.paired.a3m", pa_text,
                                            f"colabfold {paired.endpoint} {paired.mode}", paired.key)
            info.update(length=len(seq), sequence_sha256=sha256_bytes(seq.encode()),
                        unpaired=un_stats, paired=pa_stats, files=files,
                        paired_note=None if paired else (
                            "one unique protein sequence: AF3 pairs heteromers only"
                            if len(unique) == 1 else "pairing turned off (--no-pairing)"))
            if pa_stats and pa_stats["rows"] > AF3_MAX_PAIRED_ROWS and seq not in cropped:
                cropped.add(seq)
                notes.append(f"protein {label}: pairedMsa has {pa_stats['rows']} rows; official AF3 "
                             f"keeps the first {AF3_MAX_PAIRED_ROWS}")
        elif kind == "rna":
            seq = body["sequence"]
            text = f">query\n{seq}\n"
            replaced += [f"{label}.{k}" for k in ("unpairedMsa", "unpairedMsaPath") if body.get(k)]
            new = {k: v for k, v in body.items() if k not in ("unpairedMsa", "unpairedMsaPath")}
            new["unpairedMsa"] = text
            entry[kind] = new
            info.update(length=len(seq), unpaired={"rows": 1, "rows_with_hit": 0},
                        files={"unpaired": write_a3m(msa_dir / f"{label}.unpaired.a3m", text,
                                                     "query only", "")},
                        note="query only: ColabFold's MMseqs2 server has no nucleic-acid databases")
            notes.append(f"RNA {label}: unpairedMsa is the query alone; the ColabFold server has no "
                         "nucleic-acid databases")
        elif kind == "dna":
            info.update(length=len(body.get("sequence", "")),
                        note="kept as given: AF3 takes no MSA for DNA chains")
        else:
            info["note"] = "kept as given"
        chains.append(info)

    text = json.dumps(data, indent=2) + "\n"
    out_json = out_dir / f"{stem}.json"
    write_atomic(out_json, text.encode())
    if replaced:
        notes.append(f"replaced input fields: {', '.join(replaced)}")
    meta = {
        "tool": "benchmarks/targets/colabfold_msa.py",
        "tool_version": VERSION,
        "tool_sha256": sha256_file(Path(__file__)),
        "created_utc": utc_now(),
        "target": stem,
        "af3_name": data.get("name"),
        "input_json": str(in_path.resolve()),
        "input_json_sha256": sha256_bytes(raw),
        "output_json": str(out_json.resolve()),
        "output_json_sha256": sha256_bytes(text.encode()),
        "server": client.host,
        "user_agent": client.user_agent,
        "templates": "[] for every protein chain",
        "unique_protein_sequences": len(unique),
        "requests": [{"endpoint": r.endpoint, "mode": r.mode, "cache_key": r.key,
                      "sequences": len(r.sequences), **{k: v for k, v in r.record.items()
                                                        if k not in ("host", "endpoint", "mode", "key")}}
                     for r in requests],
        "chains": chains,
        "notes": notes,
        "seconds": round(time.monotonic() - started, 1),
    }
    write_atomic(out_dir / f"{stem}.msa.json", (json.dumps(meta, indent=2) + "\n").encode())
    return meta


def write_a3m(path: Path, text: str, source: str, key: str) -> dict:
    data = text.encode()
    write_atomic(path, data)
    return {"path": str(path.resolve()), "sha256": sha256_bytes(data), "bytes": len(data),
            "source": source, "cache_key": key}


def rebuild_manifest(out_dir: Path) -> int:
    """``manifest.csv``: one row per a3m file, from every metadata file in ``out_dir``."""
    rows = []
    for meta_path in sorted(out_dir.glob("*.msa.json")):
        meta = json.loads(meta_path.read_text())
        for chain in meta["chains"]:
            for kind, info in (chain.get("files") or {}).items():
                stats = chain.get(kind) or {}
                rows.append({
                    "target": meta["target"], "chain_ids": " ".join(chain["ids"]),
                    "molecule": chain["molecule"], "msa_kind": kind, "source": info["source"],
                    "rows": stats.get("rows"), "rows_with_hit": stats.get("rows_with_hit"),
                    "sha256": info["sha256"], "bytes": info["bytes"], "path": info["path"],
                    "output_json": meta["output_json"], "output_json_sha256": meta["output_json_sha256"],
                    "input_json": meta["input_json"], "input_json_sha256": meta["input_json_sha256"],
                    "cache_key": info["cache_key"], "created_utc": meta["created_utc"]})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(out_dir / "manifest.csv", buffer.getvalue().encode())
    return len(rows)


def is_done(in_path: Path, out_dir: Path) -> bool:
    """The target's metadata exists, and the input and output still have the recorded sha256."""
    meta_path = out_dir / f"{in_path.stem}.msa.json"
    out_json = out_dir / f"{in_path.stem}.json"
    if not (meta_path.exists() and out_json.exists()):
        return False
    meta = json.loads(meta_path.read_text())
    return (meta.get("input_json_sha256") == sha256_file(in_path)
            and meta.get("output_json_sha256") == sha256_file(out_json))


def collect_inputs(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        if path.is_dir():
            found += sorted(p for p in path.glob("*.json") if not p.name.endswith(".msa.json"))
        elif path.is_file():
            found.append(path)
        else:
            raise SystemExit(f"no such file or folder: {path}")
    stems = {}
    for path in found:
        if path.stem in stems:
            raise SystemExit(f"two inputs share the name {path.stem}: {stems[path.stem]} and {path}")
        stems[path.stem] = path
    return found


def dry_run(inputs: list[Path], out_dir: Path, cache_dir: Path, args) -> None:
    for path in inputs:
        state = "done" if is_done(path, out_dir) else "to do"
        data = json.loads(path.read_text())
        unique = sorted({e["protein"]["sequence"] for e in data.get("sequences", []) if "protein" in e})
        key = sequence_set_key(unique) if unique else "-"
        cached = []
        pairing = len(unique) > 1 and not args.no_pairing
        for endpoint, mode, needed in (("ticket/msa", args.msa_mode, bool(unique)),
                                       ("ticket/pair", args.pair_mode, pairing)):
            if needed:
                hit = (cache_dir / f"{endpoint.replace('/', '-')}-{mode}" / key / "result.tar.gz").exists()
                cached.append(f"{endpoint.split('/')[1]}:{'cached' if hit else 'search'}")
        print(f"{path.name}: {state}; {len(unique)} unique protein sequence(s), "
              f"{sum(map(len, unique))} residues; set {key[:12]}; {' '.join(cached) or 'no search'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="AF3 fold input JSON files, or folders of them (*.json, not recursive)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path,
                        help="the result cache and request log (default OUT_DIR/colabfold_cache)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--user-agent", default=USER_AGENT)
    parser.add_argument("--contact", default="",
                        help="appended to the User-Agent, as ColabFold asks ('tool/version contact')")
    parser.add_argument("--no-env", dest="use_env", action="store_false",
                        help="UniRef30 only (ColabFold mmseqs2_uniref); the default adds the env databases")
    parser.add_argument("--pairing", choices=("greedy", "complete"), default="greedy",
                        help="ColabFold's pairing_strategy (default greedy, as ColabFold)")
    parser.add_argument("--pair-env", action="store_true",
                        help="pair with the env databases too (ColabFold mmseqs2_uniref_env_envpair)")
    parser.add_argument("--no-pairing", action="store_true", help="pairedMsa '' for every chain")
    parser.add_argument("--max-wait", type=float, default=3 * 3600,
                        help="seconds one request may wait on the server before the target fails")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and send nothing")
    args = parser.parse_args()
    args.msa_mode = "env" if args.use_env else "all"  # use_filter stays on, as in ColabFold
    args.pair_mode = f"pair{args.pairing}" + ("-env" if args.pair_env else "")

    out_dir = args.out_dir.resolve()
    cache_dir = (args.cache_dir or out_dir / "colabfold_cache").resolve()
    inputs = collect_inputs(args.inputs)
    if any(p.resolve().parent == out_dir for p in inputs):
        raise SystemExit("--out-dir holds inputs; the outputs would be read as inputs on a rerun")
    print(f"colabfold_msa.py: {len(inputs)} input(s) -> {out_dir}; cache {cache_dir}; "
          f"modes {args.msa_mode} and {args.pair_mode}; server {args.host}")
    if args.dry_run:
        dry_run(inputs, out_dir, cache_dir, args)
        return 0

    user_agent = f"{args.user_agent} {args.contact}".strip()
    client = ColabFoldClient(args.host, user_agent, cache_dir, max_wait=args.max_wait)
    client.lock()
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for number, path in enumerate(inputs, start=1):
        head = f"[{number}/{len(inputs)}] {path.name}"
        if is_done(path, out_dir):
            print(f"{head}: done in an earlier run, kept")
            continue
        print(f"{head}", flush=True)
        try:
            meta = add_msas(path, out_dir, client, args)
        except (ApiError, ValueError, KeyError, OSError) as exc:
            failed.append(path.name)
            print(f"{head}: FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        for chain in meta["chains"]:
            if chain["molecule"] in ("protein", "rna"):
                un, pa = chain["unpaired"], chain.get("paired")
                print(f"  {chain['molecule']} {' '.join(chain['ids'])}: unpaired {un['rows']} rows"
                      + (f", paired {pa['rows']} rows ({pa['rows_with_hit']} with a hit)" if pa else ""))
        for request in meta["requests"]:
            print(f"  {request['endpoint']} {request['mode']}: ticket {request.get('id')}, "
                  f"{'cache' if request.get('cache_hit') else 'server'}")
        print(f"  wrote {meta['output_json']} in {meta['seconds']} s", flush=True)
        rebuild_manifest(out_dir)
    rows = rebuild_manifest(out_dir)
    print(f"manifest {out_dir / 'manifest.csv'}: {rows} a3m files; failed {len(failed)}: {' '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
