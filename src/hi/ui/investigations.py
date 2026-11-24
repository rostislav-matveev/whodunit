"""Saved investigations: named snapshots kept in the checkpointer's
SQLite database.

Saving copies the current thread's state to the thread 'saved:<name>';
continuing copies a snapshot to a new thread. So a snapshot never
changes and can be continued again, like a saved game.
"""

################################################################################
### setup logging
import logging

_msg = logging.getLogger(__name__)
_msg.setLevel(logging.INFO)

__all__ = []

################################################################################
### Snapshots
import uuid
from datetime import datetime

_TABLE = ( "CREATE TABLE IF NOT EXISTS saved_investigations "
           "(name TEXT PRIMARY KEY, saved_at TEXT NOT NULL)" )


def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def _copy(graph, from_thread, to_thread):
    """Copy a thread's state to an empty thread. The values pass through
    the reducers, which keep them as they are on an empty state; as from
    input_guard, so the next turn starts from the PI's message."""
    values = graph.get_state(_config(from_thread)).values
    graph.update_state(_config(to_thread), values, as_node="input_guard")


def _execute(saver, sql, *params):
    """Run SQL on the saver's connection and commit; returns the rows."""
    with saver.lock, saver.conn:
        saver.conn.execute(_TABLE)
        return saver.conn.execute(sql, params).fetchall()


def saved_names(graph):
    """Names of the saved investigations, the latest first."""
    return [ name for (name,) in
             _execute(graph.checkpointer, "SELECT name FROM saved_investigations ORDER BY saved_at DESC") ]


def save(graph, thread_id, name):
    """Save the thread's state under the name, replacing a snapshot of
    the same name."""
    graph.checkpointer.delete_thread(f"saved:{name}")
    _copy(graph, thread_id, f"saved:{name}")
    _execute(graph.checkpointer, "INSERT OR REPLACE INTO saved_investigations VALUES (?, ?)",
             name, datetime.now().isoformat())
    _msg.info(f"saved investigation {name!r}")


def resume(graph, name):
    """A new thread with the snapshot's state; returns its ID."""
    thread_id = uuid.uuid4().hex
    _copy(graph, f"saved:{name}", thread_id)
    return thread_id


__all__ += ["saved_names", "save", "resume"]
