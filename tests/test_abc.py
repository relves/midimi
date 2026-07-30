"""Tests for sequencer/abc.py — Phase 1."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import mido
from fractions import Fraction
from sequencer.abc import parse_abc, to_abc, ABCParseError, per_bar_report, chord_report, unnamed_chords

# ── Helpers ───────────────────────────────────────────────────────────────────

def _seq_simple(title="Test", tempo=120, ts="4/4", key="C"):
    """Minimal sequence dict for to_abc tests."""
    return {
        "title": title,
        "tempo_bpm": tempo,
        "time_signature": ts,
        "time_signature_parts": tuple(int(x) for x in ts.split("/")),
        "events": [],
        "duration_ms": 0,
        "total_beats": 0.0,
        "key": key,
    }

# ── Pitch/octave convention ───────────────────────────────────────────────────

class TestOctaveConvention:
    def test_middle_c_lowercase(self):
        """c (lowercase) = C5 = MIDI 72."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [72]
        assert seq["events"][0]["note_names"] == ["C5"]

    def test_uppercase_c_octave3(self):
        """C (uppercase) = C4 = MIDI 60 (middle C)."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nC4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [60]
        assert seq["events"][0]["note_names"] == ["C4"]

    def test_octave_raise(self):
        """c' = C6 = MIDI 84."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc'4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [84]

    def test_octave_lower(self):
        """C, = C3 = MIDI 48."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nC,4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [48]

    def test_accidental_sharp(self):
        """^f in key C = F#5."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n^f4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [78]  # F#5

    def test_accidental_flat(self):
        """_b = Bb5 = MIDI 82."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n_b4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [82]  # Bb5


# ── Key signature ─────────────────────────────────────────────────────────────

class TestKeySignature:
    def test_g_major_f_sharp(self):
        """In G major, bare f → F#."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:G\nf4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [78]  # F#5

    def test_natural_cancels_key_sig(self):
        """=f in G major → F natural."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:G\n=f4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [77]  # F5

    def test_bar_accidental_persists(self):
        """Accidental in bar persists to end of bar."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n^f f f f |"
        seq = parse_abc(abc)
        assert all(e["notes"] == [78] for e in seq["events"])  # all F#5

    def test_bar_accidental_resets(self):
        """Accidental resets at barline."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n^f f f f | f4 |"
        seq = parse_abc(abc)
        # Bar 1: F# F# F# F#; bar 2: F natural
        assert seq["events"][4]["notes"] == [77]  # F5


# ── Duration ──────────────────────────────────────────────────────────────────

class TestDurations:
    def test_quarter_note_L_quarter(self):
        """With L:1/4, bare note = 1 beat."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc c c c |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(1.0)

    def test_half_note(self):
        """With L:1/4, '2' = 2 beats."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc2 c2 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(2.0)

    def test_eighth_note(self):
        """With L:1/8, bare note = 0.5 beats."""
        abc = "X:1\nT:test\nM:4/4\nL:1/8\nQ:120\nK:C\ncccccccc |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(0.5)

    def test_dotted_quarter(self):
        """3/2 = dotted quarter, / = eighth."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc3/2 c/ c3/2 c/ |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(1.5)
        assert seq["events"][1]["duration_beats"] == pytest.approx(0.5)

    def test_unit_length_default_4_4(self):
        """Without L:, 4/4 meter → L=1/8."""
        abc = "X:1\nT:test\nM:4/4\nQ:120\nK:C\ncccccccc |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(0.5)

    def test_unit_length_default_3_8(self):
        """Without L:, 3/8 meter → L=1/16; c2 = 2×1/16 = 0.5 beats."""
        # 3/8 < 3/4 → L defaults to 1/16; beats_per_bar = 1.5
        # c2 = 2 * 1/16 whole = 0.5 quarter beats
        abc = "X:1\nT:test\nM:3/8\nQ:120\nK:C\nc2 c2 c2 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(0.5)

    def test_tie(self):
        """Tied notes merge duration."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc2-c2 |"
        seq = parse_abc(abc)
        assert len(seq["events"]) == 1
        assert seq["events"][0]["duration_beats"] == pytest.approx(4.0)


# ── Bar accounting ────────────────────────────────────────────────────────────

class TestBarAccounting:
    def test_over_full_bar_raises(self):
        """Bar with 4.5 beats in 4/4 should raise with bar-precise message."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc c c c c/ |"
        with pytest.raises(ABCParseError) as exc_info:
            parse_abc(abc)
        assert "bar 1" in str(exc_info.value)
        assert "4/4" in str(exc_info.value)

    def test_under_full_bar_raises(self):
        """Bar with 2 beats in 4/4 should raise."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc c |"
        with pytest.raises(ABCParseError) as exc_info:
            parse_abc(abc)
        assert "bar 1" in str(exc_info.value)

    def test_correct_bar_no_error(self):
        """Correct 4/4 bar should parse without error."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc c c c |"
        seq = parse_abc(abc)
        assert len(seq["events"]) == 4

    def test_3_4_meter(self):
        """3/4 bar with 3 quarter notes is correct."""
        abc = "X:1\nT:test\nM:3/4\nL:1/4\nQ:120\nK:C\nc c c |"
        seq = parse_abc(abc)
        assert len(seq["events"]) == 3

    def test_error_names_correct_bar(self):
        """Multi-bar: error message names the correct bar."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\nc c c c | c c c |"
        with pytest.raises(ABCParseError) as exc_info:
            parse_abc(abc)
        assert "bar 2" in str(exc_info.value)


# ── Chords ────────────────────────────────────────────────────────────────────

class TestChords:
    def test_chord_parsing(self):
        """[CEG] = C major chord."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n[CEG]4 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["notes"] == [60, 64, 67]

    def test_chord_with_duration(self):
        """[CEG]2 = chord lasting 2 beats."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n[ceg]2 [ceg]2 |"
        seq = parse_abc(abc)
        assert seq["events"][0]["duration_beats"] == pytest.approx(2.0)
        assert len(seq["events"]) == 2


# ── Repeats ───────────────────────────────────────────────────────────────────

class TestRepeats:
    def test_simple_repeat_expanded(self):
        """Simple |: ... :| expands to 2x playback."""
        abc = "X:1\nT:test\nM:4/4\nL:1/4\nQ:120\nK:C\n|: c c c c :|"
        seq = parse_abc(abc)
        # 4 events per repeat × 2 = 8 events
        assert len(seq["events"]) == 8
        # Second pass starts at beat 4
        assert seq["events"][4]["at_beat"] == pytest.approx(4.0)


# ── Round-trip ────────────────────────────────────────────────────────────────

class TestRoundTrip:
    def _round_trip(self, abc_in: str):
        seq = parse_abc(abc_in)
        abc_out = to_abc(seq)
        seq2 = parse_abc(abc_out)
        # Compare pitch, timing, duration (not velocity or label)
        assert len(seq["events"]) == len(seq2["events"]), \
            f"Event count mismatch: {len(seq['events'])} vs {len(seq2['events'])}"
        for i, (e1, e2) in enumerate(zip(seq["events"], seq2["events"])):
            assert e1["notes"] == e2["notes"], f"Event {i} notes mismatch"
            assert abs(e1["at_beat"] - e2["at_beat"]) < 0.01, f"Event {i} at_beat mismatch"
            assert abs(e1["duration_beats"] - e2["duration_beats"]) < 0.01, \
                f"Event {i} duration mismatch"

    def test_c_major_scale(self):
        abc = "X:1\nT:C Major Scale\nM:4/4\nL:1/4\nQ:120\nK:C\nc d e f | g a b c' |"
        self._round_trip(abc)

    def test_dotted_rhythms(self):
        abc = "X:1\nT:Dotted\nM:4/4\nL:1/4\nQ:120\nK:C\nc3/2 d/ e3/2 f/ |"
        self._round_trip(abc)

    def test_3_4_meter(self):
        abc = "X:1\nT:Waltz\nM:3/4\nL:1/4\nQ:120\nK:C\nc c c | d d d |"
        self._round_trip(abc)

    def test_chord_round_trip(self):
        abc = "X:1\nT:Chords\nM:4/4\nL:1/4\nQ:120\nK:C\n[ceg]2 [fac']2 |"
        self._round_trip(abc)

    def test_rests_round_trip(self):
        abc = "X:1\nT:Rests\nM:4/4\nL:1/4\nQ:120\nK:C\nc z c z |"
        self._round_trip(abc)


# ── Golden test: Ode to Joy (public domain) ───────────────────────────────────

ODE_TO_JOY_ABC = """\
X:1
T:Ode to Joy
M:4/4
L:1/4
Q:120
K:C
E E F G | G F E D | C C D E | E3/2 D/ D2 |
E E F G | G F E D | C C D E | D3/2 C/ C2 |
"""

# Expected MIDI note sequence for first 8 bars (pitch only, octave 4)
ODE_TO_JOY_NOTES = [
    64, 64, 65, 67,  # e e f g
    67, 65, 64, 62,  # g f e d
    60, 60, 62, 64,  # c c d e
    64, 62, 62,      # e. d d (dotted half: e3/2 d/ d2)
    64, 64, 65, 67,
    67, 65, 64, 62,
    60, 60, 62, 64,
    62, 60, 60,      # d. c c (d3/2 c/ c2)
]


class TestGolden:
    def test_ode_to_joy_notes(self):
        """Verify Ode to Joy parses to correct pitches."""
        seq = parse_abc(ODE_TO_JOY_ABC)
        notes = [e["notes"][0] for e in seq["events"]]
        assert notes == ODE_TO_JOY_NOTES

    def test_ode_to_joy_midi_ticks(self):
        """Verify MIDI output has correct tick values for bar 1."""
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from server import write_sequence_midi
        import tempfile, uuid

        seq = parse_abc(ODE_TO_JOY_ABC)
        seq_id = str(uuid.uuid4())[:8]
        with tempfile.TemporaryDirectory() as tmpdir:
            # Temporarily redirect GENERATED_DIR
            import server
            orig = server.GENERATED_DIR
            server.GENERATED_DIR = type(orig)(tmpdir)
            try:
                midi_path = write_sequence_midi(seq, seq_id)
                mid = mido.MidiFile(str(midi_path))
                track = mid.tracks[0]
                # Collect note_on events and their absolute ticks
                note_ons = []
                tick = 0
                for msg in track:
                    tick += msg.time
                    if msg.type == 'note_on' and msg.velocity > 0:
                        note_ons.append((tick, msg.note))
                # First 4 note_on events in bar 1: e e f g at ticks 0, 480, 960, 1440
                expected_ticks = [0, 480, 960, 1440]
                expected_notes = [64, 64, 65, 67]
                for i, (etick, enote) in enumerate(zip(expected_ticks, expected_notes)):
                    assert note_ons[i][0] == etick, f"note {i} tick mismatch"
                    assert note_ons[i][1] == enote, f"note {i} pitch mismatch"
            finally:
                server.GENERATED_DIR = orig


# ── to_abc output format ──────────────────────────────────────────────────────

class TestToAbc:
    def test_headers_present(self):
        seq = parse_abc("X:1\nT:Hello\nM:4/4\nL:1/4\nQ:100\nK:G\nc c c c |")
        out = to_abc(seq)
        assert "T:Hello" in out
        assert "M:4/4" in out
        assert "L:1/4" in out
        assert "K:G" in out

    def test_four_bars_per_line(self):
        """8 bars → 2 body lines."""
        abc = "X:1\nT:t\nM:4/4\nL:1/4\nQ:120\nK:C\n" + "c c c c |\n" * 8
        seq = parse_abc(abc)
        out = to_abc(seq)
        body = [l for l in out.splitlines() if l and not l.startswith(('X:', 'T:', 'M:', 'L:', 'Q:', 'K:'))]
        assert len(body) == 2

    def test_6_8_meter(self):
        """6/8 with correct beats."""
        abc = "X:1\nT:t\nM:6/8\nL:1/8\nQ:120\nK:C\ncde cde |"
        seq = parse_abc(abc)
        assert len(seq["events"]) == 6
        out = to_abc(seq)
        seq2 = parse_abc(out)
        assert len(seq2["events"]) == 6


class TestChordReport:
    """chord_report names what was actually notated, catching accidental typos."""

    HEAD = "X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:A\n"

    def test_sharp_g_in_key_of_a_reads_as_maj7(self):
        """The original failure: ^G in K:A gives Amaj7, not A7."""
        seq = parse_abc(self.HEAD + "[A,^CE^G]4 |")
        rows = chord_report(seq)
        assert len(rows) == 1
        assert "A-major seventh chord" in rows[0]
        assert "bar 1 beat 1" in rows[0]

    def test_natural_g_reads_as_dominant7(self):
        seq = parse_abc(self.HEAD + "[A,^CE=G]4 |")
        assert "A-dominant seventh chord" in chord_report(seq)[0]

    def test_flat_spelling(self):
        seq = parse_abc("X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:F\n[_B,DF_A]4 |")
        assert "Bb-dominant seventh chord" in chord_report(seq)[0]

    def test_dyads_and_single_notes_are_not_reported(self):
        seq = parse_abc(self.HEAD + "[CE]2 [CE]2 | A4 |")
        assert chord_report(seq) == []

    def test_bar_and_beat_positions(self):
        seq = parse_abc(self.HEAD + "[A,^CE]2 [D,^FA]2 |")
        rows = chord_report(seq)
        assert "bar 1 beat 1" in rows[0]
        assert "bar 1 beat 3" in rows[1]

    def test_multi_voice_labels_the_voice(self):
        abc = ("X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:C\nV:1\nV:2\n"
               "[V:1] c4 |\n[V:2] [CEG]4 |\n")
        rows = chord_report(parse_abc(abc))
        assert len(rows) == 1
        assert "voice 2" in rows[0]
        assert "C-major triad" in rows[0]

    def test_named_row_leads_with_the_playable_quality(self):
        seq = parse_abc(self.HEAD + "[A,^CE^G]4 |")
        assert "= A major7" in chord_report(seq)[0]


class TestUnnamedChords:
    """Chords that match no standard quality are flagged, not silently played."""

    def test_frankenchord_is_flagged(self):
        """The reported failure: [D,^CE^G] in K:D is not any chord at all."""
        seq = parse_abc("X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:D\n[D,^CE^G]4 |")
        rows = unnamed_chords(seq)
        assert len(rows) == 1
        assert "not a standard chord" in rows[0]
        assert "K:D" in rows[0]
        assert "bar 1 beat 1" in rows[0]

    def test_correctly_spelled_chord_is_not_flagged(self):
        seq = parse_abc("X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:D\n[D,FA^c]4 |")
        assert unnamed_chords(seq) == []
        assert "D major7" in chord_report(seq)[0]

    def test_inversions_and_extensions_are_not_flagged(self):
        head = "X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:C\n"
        for body in ("[EGc]4 |", "[CEGA]4 |", "[CFG]4 |", "[CEGBd]4 |"):
            assert unnamed_chords(parse_abc(head + body)) == [], body

    def test_dyads_are_never_flagged(self):
        seq = parse_abc("X:1\nT:t\nM:4/4\nL:1/4\nQ:96\nK:C\n[C^F]4 |")
        assert unnamed_chords(seq) == []


# ── Broken rhythm, tuplets, pickups and other standard ABC notation ───────────

def _durs(abc):
    return [e["duration_beats"] for e in parse_abc(abc)["events"]]


def _tune(body, meter="4/4", unit="1/4", key="C"):
    return f"X:1\nT:test\nM:{meter}\nL:{unit}\nQ:120\nK:{key}\n{body}"


class TestBrokenRhythm:
    def test_dotted_pair(self):
        """a>b lengthens a by half and shortens b to match."""
        assert _durs(_tune("|B>A c2|")) == [1.5, 0.5, 2.0]

    def test_reverse_dotted_pair(self):
        """a<b is the mirror of a>b."""
        assert _durs(_tune("|B<A c2|")) == [0.5, 1.5, 2.0]

    def test_double_broken_rhythm(self):
        """a>>b is a 7:1 split."""
        assert _durs(_tune("|B>>A c2|")) == [1.75, 0.25, 2.0]

    def test_whitespace_around_symbol(self):
        """Spaces around > are allowed."""
        assert _durs(_tune("|B > A c2|")) == [1.5, 0.5, 2.0]

    def test_preserves_bar_length(self):
        """A dotted pair leaves the bar total unchanged."""
        assert parse_abc(_tune("|B>A c2|"))["total_beats"] == 4.0

    def test_leading_symbol_is_an_error(self):
        """A broken rhythm with nothing before it cannot be applied."""
        with pytest.raises(ABCParseError, match="no preceding note"):
            parse_abc(_tune("|>A c2|"))


class TestTuplets:
    def test_triplet_compresses_to_two_units(self):
        """(3 plays 3 notes in the time of 2."""
        assert _durs(_tune("|(3ccc c2|")) == [pytest.approx(2 / 3)] * 3 + [2.0]

    def test_triplet_keeps_bar_valid(self):
        abc = _tune("|BE (3EEE EDEF|", meter="4/4", unit="1/8", key="G")
        assert parse_abc(abc)["total_beats"] == 4.0

    def test_duplet_expands_to_three_units(self):
        """(2 plays 2 notes in the time of 3."""
        assert _durs(_tune("|(2cc|", meter="3/4", unit="1/4")) == [1.5, 1.5]

    def test_explicit_ratio(self):
        """(3:2:3 states p:q:r explicitly."""
        assert _durs(_tune("|(3:2:3ccc c2|")) == [pytest.approx(2 / 3)] * 3 + [2.0]

    def test_only_r_notes_affected(self):
        """The tuplet stops applying after r notes."""
        durs = _durs(_tune("|(3ccc cc2|", meter="5/4"))
        assert durs[3] == 1.0

    def test_slur_is_not_a_tuplet(self):
        """A bare '(' is a slur and carries no duration change."""
        assert _durs(_tune("|(cd) e2|")) == [1.0, 1.0, 2.0]


class TestPickupBars:
    def test_anacrusis_allowed(self):
        """A short opening bar is a pickup."""
        seq = parse_abc(_tune("G|GEFG AFGA|", unit="1/8", key="G"))
        assert seq["total_beats"] == 4.5

    def test_pickup_and_complementary_final_bar(self):
        """Pickup plus a short closing bar that completes it."""
        parse_abc(_tune("c|c c c c|c c c|"))

    def test_final_bar_short_without_pickup_raises(self):
        """A short last bar is only legal as a pickup's complement."""
        with pytest.raises(ABCParseError, match="bar 2"):
            parse_abc(_tune("c c c c|c c c|"))

    def test_single_short_bar_raises(self):
        """One short bar on its own is not a pickup."""
        with pytest.raises(ABCParseError, match="bar 1"):
            parse_abc(_tune("c c|"))

    def test_part_boundary_split_bar(self):
        """Two adjacent short bars making one full bar — a part boundary."""
        parse_abc(_tune("|c c c c|c c|c c|c c c c|"))

    def test_mid_tune_short_bar_still_raises(self):
        """A lone short bar mid-tune remains an error."""
        with pytest.raises(ABCParseError, match="bar 2"):
            parse_abc(_tune("c c c c|c c|c c c c|c c c c|"))

    def test_mid_tune_long_bar_still_raises(self):
        """An over-long bar is always an error, pickup or not."""
        with pytest.raises(ABCParseError, match="bar 3"):
            parse_abc(_tune("c|c c c c|c c c c c c|c c c|"))

    def test_over_long_first_bar_raises(self):
        """A pickup is short by definition; a long opening bar is wrong."""
        with pytest.raises(ABCParseError, match="bar 1"):
            parse_abc(_tune("c c c c c c|c c c c|"))


class TestVariantEndings:
    def test_endings_straddling_the_repeat(self):
        """|1 ... :|2 ... — the published form, ending 2 after the :|."""
        seq = parse_abc(_tune("|:C4:|1 D4:|2 E4|"))
        # section, ending 1, section again, then ending 2
        assert [e["label"] for e in seq["events"]] == ["C4", "D4", "C4", "E4"]

    def test_endings_before_the_repeat(self):
        """[1 ... [2 ... :| — both endings inside the repeat."""
        seq = parse_abc(_tune("|:C4[1 D4[2 E4:|"))
        assert [e["label"] for e in seq["events"]] == ["C4", "D4", "C4", "E4"]

    def test_second_ending_matches_first_length(self):
        """A two-bar first ending gives a two-bar second ending."""
        seq = parse_abc(_tune("|:C4:|1 D4|D4:|2 E4|E4|"))
        assert seq["total_beats"] == 24.0

    def test_plain_repeat_still_doubles(self):
        seq = parse_abc(_tune("|:C4:|"))
        assert seq["total_beats"] == 8.0


class TestGraceNotes:
    def test_grace_notes_steal_no_time(self):
        """{c} is ornamental and must not consume a beat."""
        assert _durs(_tune("|{c}e G c2|")) == [1.0, 1.0, 2.0]

    def test_grace_notes_keep_bar_valid(self):
        parse_abc(_tune("|{c}e G c>d|"))


class TestMidTuneFields:
    def test_inline_meter_change(self):
        """[M:2/4] changes how following bars are measured."""
        parse_abc(_tune("|c c c c|[M:2/4]c c|[M:4/4]c c c c|"))

    def test_field_line_meter_change(self):
        """An M: line inside the body changes the meter too."""
        parse_abc(_tune("|c c c c|\nM:2/4\n|c c|"))

    def test_field_line_key_change_is_not_played(self):
        """A K: line in the body is a key change, not four notes."""
        seq = parse_abc(_tune("|c c c c|\nK:G\n|c c c c|"))
        assert len(seq["events"]) == 8

    def test_field_line_unit_length_change(self):
        """An L: line rescales the durations that follow."""
        seq = parse_abc(_tune("|c c c c|\nL:1/8\n|cccc cccc|"))
        assert seq["events"][-1]["duration_beats"] == 0.5

    def test_inline_voice_switch_still_rejected(self):
        with pytest.raises(ABCParseError, match="voice switching"):
            parse_abc(_tune("|c c [V:2]c c|"))


class TestBarlineForms:
    def test_thick_thin_start_barline(self):
        """[| opens a tune and is not the start of a chord."""
        seq = parse_abc(_tune("[|c c c c|c c c c|]"))
        assert len(seq["events"]) == 8

    def test_chord_does_not_span_lines(self):
        """An unclosed [ must not swallow the following lines."""
        seq = parse_abc(_tune("|c c c c|\n|c c c c|"))
        assert len(seq["events"]) == 8

    def test_trailing_bang_is_a_line_break(self):
        """A lone '!' ending a line is the deprecated line-break directive."""
        seq = parse_abc(_tune("|c c c c|!\n|c c c c|"))
        assert len(seq["events"]) == 8

    def test_arpeggio_decoration_accepted(self):
        parse_abc(_tune("|!arpeggio![ceg]4|"))

    def test_dal_segno_decoration_accepted(self):
        """Decorations are matched case-insensitively."""
        parse_abc(_tune("|!D.C.!c c c c|"))


# ── Accidental spelling on the way back out ───────────────────────────────────

class TestAccidentalSerialization:
    def _roundtrip(self, abc):
        s1 = parse_abc(abc)
        s2 = parse_abc(to_abc(s1))
        return s1, s2

    def _notes(self, seq):
        return [e["notes"] for e in seq["events"]]

    def test_natural_after_bar_accidental_written_explicitly(self):
        """A natural following a flat in the same bar needs '=', not a bare letter."""
        out = to_abc(parse_abc(_tune("|_D2 =D2|")))
        assert "=D" in out

    def test_natural_after_bar_accidental_round_trips(self):
        s1, s2 = self._roundtrip(_tune("|_D2 =D2|"))
        assert self._notes(s1) == self._notes(s2)

    def test_bar_accidental_does_not_leak_across_barline(self):
        """The flat applies to its own bar only; the next bar's D is natural."""
        s1, s2 = self._roundtrip(_tune("|_D2 z2|D2 z2|"))
        assert self._notes(s1) == self._notes(s2)

    def test_natural_against_key_signature_written_explicitly(self):
        """In F major, B is flat by default, so a natural B needs '='."""
        out = to_abc(parse_abc(_tune("|=B2 z2|", key="F")))
        assert "=B" in out

    def test_natural_against_key_signature_round_trips(self):
        s1, s2 = self._roundtrip(_tune("|=B2 z2|", key="F"))
        assert self._notes(s1) == self._notes(s2)

    def test_key_signature_accidental_still_emitted(self):
        """Spelling a key-implied flat explicitly stays valid."""
        s1, s2 = self._roundtrip(_tune("|_B2 z2|", key="F"))
        assert self._notes(s1) == self._notes(s2)

    def test_chord_accidentals_round_trip(self):
        s1, s2 = self._roundtrip(_tune("|[_E_G]4|", key="C"))
        assert self._notes(s1) == self._notes(s2)

    def test_sharp_then_natural_in_one_bar(self):
        s1, s2 = self._roundtrip(_tune("|^F =F z2|", key="C"))
        assert self._notes(s1) == self._notes(s2)


class TestInvisibleRests:
    def test_x_takes_time_like_a_rest(self):
        """x is an invisible rest and still occupies its duration."""
        seq = parse_abc(_tune("|x2 c2|"))
        assert seq["events"][0]["at_beat"] == 2.0
        assert seq["total_beats"] == 4.0

    def test_x_alone_fills_a_bar(self):
        """A bar of invisible rests is a full bar, not an empty one."""
        parse_abc(_tune("|x4|c c c c|"))

    def test_y_spacer_takes_no_time(self):
        """y is a typesetting spacer with no duration."""
        assert parse_abc(_tune("|c y c c c|"))["total_beats"] == 4.0


class TestChordSymbols:
    def test_symbols_captured_with_their_beat(self):
        seq = parse_abc(_tune('|"Cmaj7"c c "G7"c c|'))
        assert seq["chord_symbols"] == [
            {"at_beat": 0.0, "symbol": "Cmaj7"},
            {"at_beat": 2.0, "symbol": "G7"},
        ]

    def test_symbol_on_a_rest_is_kept(self):
        """Changes commonly sit over a rest, where there is no note to attach to."""
        seq = parse_abc(_tune('|"Am7"z2 "D7"c2|'))
        assert [s["symbol"] for s in seq["chord_symbols"]] == ["Am7", "D7"]

    def test_text_annotations_are_not_chords(self):
        """A leading ^_<>@ marks free text, not a guitar chord."""
        seq = parse_abc(_tune('|"^fine"c c "C"c c|'))
        assert [s["symbol"] for s in seq["chord_symbols"]] == ["C"]

    def test_symbols_round_trip(self):
        abc = _tune('|"Cmaj7"c c "G7"c c|"Am7"z2 "D7"c2|')
        seq = parse_abc(abc)
        assert parse_abc(to_abc(seq))["chord_symbols"] == seq["chord_symbols"]

    def test_symbols_appear_in_serialized_abc(self):
        out = to_abc(parse_abc(_tune('|"Cmaj7"c c "G7"c c|')))
        assert '"Cmaj7"' in out and '"G7"' in out

    def test_change_under_a_held_note_splits_it_with_a_tie(self):
        """A chord can only precede a token, so the held note is broken and tied."""
        seq = parse_abc(_tune('|"C"c4|', meter="4/4"))
        seq["chord_symbols"].append({"at_beat": 2.0, "symbol": "G7"})
        out = to_abc(seq)
        assert '"G7"' in out
        # The tie keeps it one four-beat note
        reparsed = parse_abc(out)
        assert [e["duration_beats"] for e in reparsed["events"]] == [4.0]

    def test_two_symbols_on_one_beat_both_kept(self):
        seq = parse_abc(_tune('|"C""(alt)"c4|'))
        assert len(seq["chord_symbols"]) == 2

    def test_trailing_turnaround_survives(self):
        """Changes written past the last note must not be dropped."""
        seq = parse_abc(_tune('|c c c c|"G7"z4|'))
        assert [s["symbol"] for s in seq["chord_symbols"]] == ["G7"]
        assert parse_abc(to_abc(seq))["chord_symbols"] == seq["chord_symbols"]

    def test_no_symbols_gives_empty_list(self):
        assert parse_abc(_tune("|c c c c|"))["chord_symbols"] == []


class TestBarReportDefersToParser:
    def test_parsed_abc_reports_no_bar_errors(self):
        """parse_abc already refuses bad bars, so nothing is left to report."""
        seq = parse_abc(_tune("c|c c c c|c c c|"))
        assert per_bar_report(seq) == []

    def test_tie_across_barline_is_not_reported(self):
        """A note spanning a barline fills both bars, not neither."""
        seq = parse_abc(_tune("|c4-|c4|"))
        assert per_bar_report(seq) == []

    def test_rests_do_not_look_like_a_short_bar(self):
        seq = parse_abc(_tune("|c2 z2|c4|"))
        assert per_bar_report(seq) == []
