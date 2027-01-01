"""An encrypted socket that one thread may read while another writes.

An OpenSSL connection must not be used by two threads at once. Python 3.11
doesn't guard against it, and websockets' sync client reads and writes from
different threads: about one connection in five then hung while opening.
"""
import select
import ssl
import threading
import time


class ThreadSafeSSLSocket(ssl.SSLSocket):
    """Each read or write takes a lock and never blocks holding it; waiting
    for the network happens between tries. Set it as a context's
    sslsocket_class."""

    _lock = None  # set by share(), once the TLS handshake is done
    _wait = None

    def share(self) -> None:
        self._wait = self.gettimeout()
        super().settimeout(0)
        self._lock = threading.Lock()

    def settimeout(self, value) -> None:
        if self._lock is None:
            super().settimeout(value)
        else:
            self._wait = value

    def gettimeout(self):
        return super().gettimeout() if self._lock is None else self._wait

    def _retry(self, step):
        deadline = None if self._wait is None else time.monotonic() + self._wait
        while True:
            try:
                with self._lock:
                    return step()
            except ssl.SSLWantReadError:
                event = select.POLLIN
            except ssl.SSLWantWriteError:
                event = select.POLLOUT
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                raise TimeoutError("timed out")
            poll = select.poll()
            poll.register(self.fileno(), event)  # ValueError once closed
            poll.poll(None if left is None else left * 1000)

    def recv(self, buflen=1024, flags=0):
        if self._lock is None:
            return super().recv(buflen, flags)
        try:
            return self._retry(lambda: ssl.SSLSocket.read(self, buflen))
        except ValueError:  # closed by the other thread meanwhile
            return b""

    def recv_into(self, buffer, nbytes=None, flags=0):  # what http.client reads with
        if self._lock is None:
            return super().recv_into(buffer, nbytes, flags)
        size = nbytes or memoryview(buffer).nbytes
        try:
            return self._retry(lambda: ssl.SSLSocket.read(self, size, buffer))
        except ValueError:
            return 0

    def _write(self, data):
        if self._sslobj is None:
            raise OSError("the connection is closed")
        return self._sslobj.write(data)

    def send(self, data, flags=0):
        if self._lock is None:
            return super().send(data, flags)
        return self._retry(lambda: self._write(data))

    def sendall(self, data, flags=0):
        if self._lock is None:
            return super().sendall(data, flags)
        view = memoryview(data).cast("B")
        while view:
            view = view[self.send(view):]

    def shutdown(self, how) -> None:
        if self._lock is None:
            super().shutdown(how)
            return
        with self._lock:
            super().shutdown(how)  # also wakes a thread waiting in _retry
