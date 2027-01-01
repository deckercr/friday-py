"""
One streamed turn's outgoing audio, between the mic thread and the sender.

The listener puts each recorded chunk in as it is recorded, then ends the
turn: END (the tray's own fallback asks the backend to end it now) or CANCEL
(the tray dropped it). A barge-in's turn is held here until her reply is
over, so the sender may start long after the first chunk arrived. Once the
backend has ended the turn, close() discards whatever is left: there is
nothing more worth sending.
"""
import collections
import threading

END = object()
CANCEL = object()
CALLED = object()  # her name was said at this point of the turn


class TurnOutbox:
    def __init__(self, turn_id: int, follow_up: bool, pre_roll_bytes: int, pre_roll_voiced_seconds: float,
                 limit: float = 300.0, level: "float | None" = None):
        self.limit = limit  # what counts as speech in this room
        self.level = level  # how loud the person talks, once known
        self.turn_id = turn_id
        self.follow_up = follow_up
        self.pre_roll_bytes = pre_roll_bytes
        self.pre_roll_voiced_seconds = pre_roll_voiced_seconds
        self._items = collections.deque()
        self._cond = threading.Condition()
        self._ended = False
        self._cancelled = False
        self._sent = False
        self._closed = False
        self._started = False  # a get() has happened: the turn is on its way

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def cancelled(self) -> bool:
        """The listener dropped the turn (CANCEL): it has already moved on."""
        with self._cond:
            return self._cancelled

    @property
    def sent(self) -> bool:
        """The listener ended the turn locally with send=True (END)."""
        with self._cond:
            return self._sent

    def put_audio(self, chunk: bytes) -> None:
        with self._cond:
            if self._ended or self._closed:
                return
            self._items.append(chunk)
            self._cond.notify_all()

    def put_called(self) -> None:
        self.put_audio(CALLED)

    def end(self, send: bool) -> None:
        """END when send, else CANCEL; only the first call counts."""
        with self._cond:
            if self._ended or self._closed:
                return
            self._ended = True
            self._cancelled = not send
            self._sent = send
            self._items.append(END if send else CANCEL)
            self._cond.notify_all()

    def close(self) -> None:
        """No more items: a blocked get() returns None, as does every later one."""
        with self._cond:
            self._closed = True
            self._items.clear()
            self._cond.notify_all()

    def get(self, timeout: float) -> "bytes | object | None":
        """The next chunk, END or CANCEL; None when closed or after `timeout` seconds."""
        with self._cond:
            self._started = True
            self._cond.wait_for(lambda: self._items or self._closed, timeout)
            if self._closed or not self._items:
                return None
            return self._items.popleft()

    def cancelled_before_start(self) -> bool:
        """Dropped before anything was taken out: the turn need never start."""
        with self._cond:
            return self._cancelled and not self._started
