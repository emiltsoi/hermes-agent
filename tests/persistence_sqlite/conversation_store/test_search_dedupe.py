"""Logical-message dedupe in the store's search read path.

Compaction sets ``active = 0`` on the rows it archives and every re-insert guard filters
``active = 1``, so an archived row is invisible to the guard and a re-flush writes the same
logical message again as a new physical row. Search reads ``(active = 1 OR compacted = 1)``, so
those copies are reader-visible: one logical message can occupy several result rows and several
slots of the caller's ``limit`` window.

The behaviour under test: physical rows of one session that share a ``message_uid`` are ONE
logical message to a search. The read path collapses them to the newest physical row before the
caller's window is filled, and never collapses rows whose uid was not recorded (NULL/empty, or a
row shape without the key).
"""

from __future__ import annotations

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session

UID_A = "a" * 32
UID_B = "b" * 32


@pytest.fixture()
def db(tmp_path):
    """A StoreHolder over a temp database file."""
    holder = StoreHolder(db_path=tmp_path / "test_state.db")
    yield holder
    holder.close()


def _add(db, session_id, content, uid, timestamp, role="user"):
    """One physical row; ``uid`` is the durable identity it shares with its copies."""
    return append_message(db, session_id, role=role, content=content, timestamp=timestamp, message_uid=uid)


def _archive(db, row_id):
    """What compaction does to the row it leaves behind: inactive but still discoverable."""
    db._write_sql("UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (row_id,))


def _uid(db, row_id):
    return db._read_one("SELECT message_uid FROM messages WHERE id = ?", (row_id,))[0]


class TestLogicalMessageDedupe:
    def test_search_returns_one_row_per_logical_message(self, db):
        create_session(db, session_id="s_dupe", source="cli")
        # One logical message, two physical rows: the compacted original and the re-flushed copy.
        archived = _add(db, "s_dupe", "needle archived copy", UID_A, 100)
        _archive(db, archived)
        live = _add(db, "s_dupe", "needle live copy", UID_A, 101)

        rows = search_messages(db, "needle", limit=10, sort="newest")

        assert [row["id"] for row in rows] == [live], "copies of one logical message collapse to the newest row"
        assert all("message_uid" not in row for row in rows), "the dedupe key is internal, not result shape"

    def test_search_does_not_collapse_distinct_message_uids(self, db):
        create_session(db, session_id="s_dupe", source="cli")
        first = _add(db, "s_dupe", "needle first message", UID_A, 200)
        second = _add(db, "s_dupe", "needle second message", UID_B, 201)

        rows = search_messages(db, "needle", limit=10, sort="newest")

        assert {row["id"] for row in rows} == {first, second}, "two logical messages stay two hits"

    def test_duplicate_copies_do_not_consume_the_limit_window(self, db):
        create_session(db, session_id="s_dupe", source="cli")
        distinct = [_add(db, "s_dupe", f"needle distinct {i}", f"{i}" * 32, 300 + i) for i in range(2)]
        # The copies are the NEWEST rows, so a limit of 3 fills from them first.
        for i in range(5):
            copy = _add(db, "s_dupe", f"needle duplicate copy {i}", UID_A, 400 + i)
            if i < 4:
                _archive(db, copy)

        rows = search_messages(db, "needle", limit=3, sort="newest")

        assert len(rows) == 3, "a limit of 3 counts three logical messages, not three physical rows"
        assert len({_uid(db, row["id"]) for row in rows}) == 3
        assert set(distinct) <= {row["id"] for row in rows}
        assert max(row["id"] for row in rows if _uid(db, row["id"]) == UID_A) in {row["id"] for row in rows}

    def test_dedupe_holds_on_the_substring_route(self, db):
        """A lone CJK character routes through the LIKE scan, not the FTS index."""
        create_session(db, session_id="s_dupe", source="cli")
        archived = _add(db, "s_dupe", "猫 archived copy", UID_A, 600)
        _archive(db, archived)
        live = _add(db, "s_dupe", "猫 live copy", UID_A, 601)

        rows = search_messages(db, "猫", limit=10)

        assert [row["id"] for row in rows] == [live]

    # TOMBSTONE. Fires when persistence/sqlite/conversation/_store/search.py:722-724 (the
    # `search_messages` pass-through that offsets the SQL window before dedupe runs) stops
    # being the window's owner — i.e. when dedupe moves into SQL and `offset` starts counting
    # LOGICAL messages. That trigger OBSOLETES this fixture: it pins today's accepted limitation,
    # not a protection. When it fires, DELETE this test or INVERT it (two pages must then agree);
    # never loosen it into passing either way.
    def test_a_duplicate_straddling_the_offset_boundary_is_served_once(self, db):
        """``offset`` counts PHYSICAL rows, so the duplicate pair straddles the page boundary."""
        create_session(db, session_id="s_dupe", source="cli")
        # Physical rows: [A original, B, A newer] — the two copies of uid X straddle the boundary.
        _add(db, "s_dupe", "needle A original", UID_A, 700)
        b_row = _add(db, "s_dupe", "needle B", UID_B, 701)
        newer = _add(db, "s_dupe", "needle A newer", UID_A, 702)

        first_page = search_messages(db, "needle", limit=1, offset=0, sort="oldest")
        second_page = search_messages(db, "needle", limit=1, offset=2, sort="oldest")

        # The two pages do not return the same logical message twice: page 1 is B, page 2 is the
        # surviving copy of A. Collapsing per call drops the older copy the boundary straddles.
        assert [row["id"] for row in first_page] == [b_row]
        assert [row["id"] for row in second_page] == [newer]
        assert _uid(db, first_page[0]["id"]) != _uid(db, second_page[0]["id"])
        # The accepted limitation, pinned: offset counts PHYSICAL rows, so offset 2 is the third
        # physical row — the duplicate's own copy — not the second logical message. The older copy
        # the collapse drops still occupies offset 1, so a caller stepping by 1 serves B twice.
        assert [row["id"] for row in search_messages(db, "needle", limit=1, offset=1, sort="oldest")] == [b_row]

    def test_dedupe_is_scoped_per_session(self, db):
        create_session(db, session_id="s_a", source="cli")
        create_session(db, session_id="s_b", source="cli")
        first = _add(db, "s_a", "needle same uid", UID_A, 500)
        second = _add(db, "s_b", "needle same uid", UID_A, 501)

        rows = search_messages(db, "needle", limit=10, sort="newest")

        assert {row["id"] for row in rows} == {first, second}, "a uid identifies a message within its session"


class TestDedupeRowShapes:
    """The collapse rule itself, on row shapes no live query produces."""

    @staticmethod
    def _dedupe():
        from persistence.sqlite.conversation._store.search import _dedupe_search_rows

        return _dedupe_search_rows

    def test_rows_without_a_recorded_uid_are_never_collapsed(self):
        rows = [
            {"id": 1, "session_id": "s_a", "message_uid": None},
            {"id": 2, "session_id": "s_a", "message_uid": ""},
            {"id": 3, "session_id": "s_a"},
            {"id": 4, "session_id": "s_a", "message_uid": "   "},
        ]

        assert self._dedupe()(rows, limit=10) == rows

    def test_newest_physical_copy_wins(self):
        rows = [
            {"id": 7, "session_id": "s_a", "message_uid": UID_A},
            {"id": 9, "session_id": "s_a", "message_uid": UID_A},
            {"id": 8, "session_id": "s_a", "message_uid": UID_A},
        ]

        assert [row["id"] for row in self._dedupe()(rows, limit=10)] == [9]

    def test_limit_zero_is_empty_and_a_negative_limit_is_unbounded(self):
        rows = [
            {"id": 1, "session_id": "s_a", "message_uid": UID_A},
            {"id": 2, "session_id": "s_a", "message_uid": UID_B},
        ]

        assert self._dedupe()(rows, limit=0) == []
        assert [row["id"] for row in self._dedupe()(rows, limit=-1)] == [1, 2]
