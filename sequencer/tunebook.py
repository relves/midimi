"""Bundled ABC tunebook — a searchable library of real tunes.

The tunes live as plain .abc files under tunes/, grouped into collections by
directory.  Unlike the music21 corpus, these are already ABC, so they are loaded
as ABC directly: chord symbols ("Cmaj7"), ornaments and phrasing survive intact
rather than being flattened by a round-trip through another format.

The index is built once per process by scanning the directory.  It is small
(~120 files), so there is nothing to precompute or store.
"""

from __future__ import annotations

import re
from pathlib import Path

from sequencer.abc import parse_abc

TUNEBOOK_DIR = Path(__file__).resolve().parent.parent / "tunes"

# Prefix distinguishing a tunebook entry from a music21 corpus path
TUNEBOOK_PREFIX = "tunebook:"

_FIELD_RE = re.compile(r'^([A-Za-z]):\s*(.*)$')

# Header fields worth indexing, mapped to the key we expose
_INDEXED_FIELDS = {
    'T': 'titles',
    'C': 'composer',
    'M': 'meter',
    'K': 'key',
    'R': 'rhythm',
    'N': 'notes',
    'Z': 'transcriber',
    'O': 'origin',
    'S': 'source',
}

_index_cache: list[dict] | None = None


def _split_tunes(text: str) -> list[str]:
    """Split a file into individual tunes on X: lines.

    Nearly every file holds exactly one tune; a handful hold two.
    """
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith('X:')]
    if not starts:
        return []
    if starts[0] > 0:
        # Preamble before the first X: belongs to the first tune
        starts[0] = 0
    chunks = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        chunk = '\n'.join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk + '\n')
    return chunks


def _read_headers(tune_text: str) -> dict:
    """Collect the header fields of one tune, stopping at the music."""
    out: dict[str, object] = {'titles': []}
    for line in tune_text.splitlines():
        m = _FIELD_RE.match(line)
        if not m:
            # A non-field line means the body has started; K: ends the header
            if out.get('key'):
                break
            continue
        letter, value = m.group(1), m.group(2).strip()
        key = _INDEXED_FIELDS.get(letter)
        if key == 'titles':
            if value:
                out['titles'].append(value)
        elif key == 'notes':
            out.setdefault('notes', [])
            if value:
                out['notes'].append(value)
        elif key:
            out.setdefault(key, value)
    return out


def _build_index() -> list[dict]:
    """Scan the tunebook directory and index every tune found."""
    entries: list[dict] = []
    if not TUNEBOOK_DIR.is_dir():
        return entries

    for path in sorted(TUNEBOOK_DIR.rglob('*.abc')):
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        rel = path.relative_to(TUNEBOOK_DIR)
        collection = rel.parent.as_posix() if rel.parent.as_posix() != '.' else ''
        chunks = _split_tunes(text)
        for n, chunk in enumerate(chunks, 1):
            h = _read_headers(chunk)
            titles = h.get('titles') or [rel.stem]
            suffix = f"#{n}" if len(chunks) > 1 else ''
            # Whether the tune actually plays; transcription errors are common
            playable, error, voices = True, '', 1
            try:
                seq = parse_abc(chunk)
                voices = len(seq.get('voices') or []) or 1
            except Exception as e:
                playable = False
                error = str(e).strip().splitlines()[0] if str(e).strip() else 'parse failed'
            entries.append({
                'tunebook_path': f"{TUNEBOOK_PREFIX}{rel.as_posix()}{suffix}",
                'title': titles[0],
                'alt_titles': titles[1:],
                'composer': h.get('composer', ''),
                'collection': collection,
                'meter': h.get('meter', ''),
                'key': h.get('key', ''),
                'rhythm': h.get('rhythm', ''),
                'transcriber': h.get('transcriber', ''),
                'origin': h.get('origin', '') or h.get('source', ''),
                'notes': '; '.join(h.get('notes') or []),
                'voices': voices,
                'playable': playable,
                'error': error,
                'abc': chunk,
            })
    return entries


def index(refresh: bool = False) -> list[dict]:
    """The tunebook index, built on first use."""
    global _index_cache
    if _index_cache is None or refresh:
        _index_cache = _build_index()
    return _index_cache


def stats() -> dict:
    """Counts for reporting: how much of the library is actually usable."""
    all_entries = index()
    playable = [e for e in all_entries if e['playable']]
    collections: dict[str, int] = {}
    for e in playable:
        collections[e['collection']] = collections.get(e['collection'], 0) + 1
    return {
        'total': len(all_entries),
        'playable': len(playable),
        'unplayable': len(all_entries) - len(playable),
        'collections': collections,
    }


def _score(entry: dict, terms: list[str]) -> int:
    """Rank an entry against query terms; 0 means no match."""
    title = entry['title'].lower()
    haystacks = [
        (title, 8),
        (' '.join(entry['alt_titles']).lower(), 6),
        (entry['composer'].lower(), 4),
        (entry['collection'].lower(), 2),
        (entry['rhythm'].lower(), 2),
        (entry['notes'].lower(), 1),
    ]
    total = 0
    for term in terms:
        best = 0
        for text, weight in haystacks:
            if not text:
                continue
            if text == term:
                best = max(best, weight * 3)
            elif re.search(rf'\b{re.escape(term)}', text):
                best = max(best, weight * 2)
            elif term in text:
                best = max(best, weight)
        if best == 0:
            return 0  # every term must match somewhere
        total += best
    return total


def search(query: str, max_results: int = 5, include_unplayable: bool = False) -> list[dict]:
    """Search the tunebook by title, composer, collection or provenance.

    Tunes that do not parse are excluded unless asked for, since they cannot be
    played or sequenced.
    """
    terms = [t for t in re.split(r'\s+', query.lower().strip()) if t]
    pool = [e for e in index() if e['playable'] or include_unplayable]
    if not terms:
        results = pool
    else:
        scored = [(_score(e, terms), e) for e in pool]
        results = [e for s, e in sorted(
            (p for p in scored if p[0] > 0),
            key=lambda p: (-p[0], p[1]['title'].lower()),
        )]
    return [{k: v for k, v in e.items() if k != 'abc'} for e in results[:max_results]]


def load(tunebook_path: str) -> str:
    """Return the raw ABC text for a tunebook path.

    Raises ValueError if the path does not name a tune in the index.
    """
    wanted = tunebook_path.strip()
    if not wanted.startswith(TUNEBOOK_PREFIX):
        wanted = TUNEBOOK_PREFIX + wanted
    for e in index():
        if e['tunebook_path'] == wanted:
            return e['abc']
    # Fall back to a case-insensitive match, then a unique title match
    lowered = wanted.lower()
    for e in index():
        if e['tunebook_path'].lower() == lowered:
            return e['abc']
    bare = wanted[len(TUNEBOOK_PREFIX):].lower()
    hits = [e for e in index() if e['title'].lower() == bare]
    if len(hits) == 1:
        return hits[0]['abc']
    raise ValueError(f"Tune not found in tunebook: {tunebook_path!r}")


def is_tunebook_path(path: str) -> bool:
    return path.strip().lower().startswith(TUNEBOOK_PREFIX)
