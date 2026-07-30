"""Tests for the bundled ABC tunebook (sequencer/tunebook.py)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest

from sequencer import tunebook
from sequencer.abc import parse_abc, to_abc


class TestIndex:
    def test_index_is_not_empty(self):
        assert len(tunebook.index()) > 100

    def test_index_is_cached(self):
        assert tunebook.index() is tunebook.index()

    def test_every_entry_has_a_title_and_path(self):
        for e in tunebook.index():
            assert e["title"], e["tunebook_path"]
            assert e["tunebook_path"].startswith(tunebook.TUNEBOOK_PREFIX)

    def test_paths_are_unique(self):
        paths = [e["tunebook_path"] for e in tunebook.index()]
        assert len(paths) == len(set(paths))

    def test_collections_present(self):
        collections = {e["collection"] for e in tunebook.index()}
        assert "Jazz songs" in collections
        assert "Sally Sloane" in collections

    def test_multi_tune_file_indexed_separately(self):
        """The one file holding two tunes yields two entries."""
        vivaldi = [e for e in tunebook.index() if "Vivaldi" in e["tunebook_path"]]
        assert len(vivaldi) == 2
        assert vivaldi[0]["tunebook_path"] != vivaldi[1]["tunebook_path"]

    def test_unplayable_entries_record_their_error(self):
        for e in tunebook.index():
            if not e["playable"]:
                assert e["error"]

    def test_stats_add_up(self):
        st = tunebook.stats()
        assert st["playable"] + st["unplayable"] == st["total"]
        assert st["playable"] > 90


class TestSearch:
    def test_finds_by_title(self):
        hits = tunebook.search("moon river")
        assert hits and hits[0]["title"].lower().startswith("moon river")

    def test_finds_by_partial_word(self):
        assert any("Washerwoman" in h["title"] for h in tunebook.search("washerwoman"))

    def test_finds_by_collection(self):
        hits = tunebook.search("jazz", max_results=5)
        assert hits and all(h["collection"] == "Jazz songs" for h in hits)

    def test_all_terms_must_match(self):
        assert tunebook.search("moon river zzzznotatune") == []

    def test_respects_max_results(self):
        assert len(tunebook.search("waltz", max_results=2)) <= 2

    def test_unplayable_excluded_by_default(self):
        for h in tunebook.search("", max_results=200):
            assert h["playable"]

    def test_unplayable_can_be_included(self):
        every = tunebook.search("", max_results=500, include_unplayable=True)
        assert any(not h["playable"] for h in every)

    def test_results_omit_the_abc_body(self):
        """Search results are metadata; the notes come from load()."""
        for h in tunebook.search("waltz", max_results=3):
            assert "abc" not in h

    def test_empty_query_lists_tunes(self):
        assert len(tunebook.search("", max_results=5)) == 5


class TestLoad:
    def test_load_returns_abc(self):
        abc = tunebook.load("tunebook:Jazz songs/Moon River.abc")
        assert "T:Moon River" in abc

    def test_load_without_prefix(self):
        assert tunebook.load("Jazz songs/Moon River.abc").startswith("X:")

    def test_load_unknown_path_raises(self):
        with pytest.raises(ValueError, match="not found"):
            tunebook.load("tunebook:Nope/Nothing.abc")

    def test_every_playable_entry_loads_and_parses(self):
        for e in tunebook.index():
            if e["playable"]:
                parse_abc(tunebook.load(e["tunebook_path"]))

    def test_is_tunebook_path(self):
        assert tunebook.is_tunebook_path("tunebook:Jazz songs/Moon River.abc")
        assert not tunebook.is_tunebook_path("bach/bwv1.6.mxl")


class TestLibraryRoundTrip:
    """Importing a tune must not quietly alter it."""

    def _playable(self):
        return [e for e in tunebook.index() if e["playable"]]

    def test_notes_and_durations_survive_round_trip(self):
        for e in self._playable():
            s1 = parse_abc(tunebook.load(e["tunebook_path"]))
            s2 = parse_abc(to_abc(s1))
            d1 = [x["duration_beats"] for x in s1["events"]]
            d2 = [x["duration_beats"] for x in s2["events"]]
            n1 = [x["notes"] for x in s1["events"]]
            n2 = [x["notes"] for x in s2["events"]]
            assert d1 == d2, f"{e['title']}: durations drifted"
            assert n1 == n2, f"{e['title']}: pitches drifted"

    def test_chord_symbols_survive_round_trip(self):
        checked = 0
        for e in self._playable():
            s1 = parse_abc(tunebook.load(e["tunebook_path"]))
            if not s1["chord_symbols"]:
                continue
            checked += 1
            s2 = parse_abc(to_abc(s1))
            a = sorted((round(x["at_beat"], 4), x["symbol"]) for x in s1["chord_symbols"])
            b = sorted((round(x["at_beat"], 4), x["symbol"]) for x in s2["chord_symbols"])
            assert a == b, f"{e['title']}: changes drifted"
        assert checked > 20, "expected many tunes to carry chord changes"

    def test_jazz_tunes_carry_changes(self):
        jazz = [e for e in self._playable() if e["collection"] == "Jazz songs"]
        with_changes = [
            e for e in jazz
            if parse_abc(tunebook.load(e["tunebook_path"]))["chord_symbols"]
        ]
        assert len(with_changes) > len(jazz) // 2
