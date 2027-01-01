"""The locks of the processes that open files people give her (picture_worker.py,
document_worker.py). Those run on their own, with `-I`, and this is one of the
few files of Friday's they load: nothing in it may import another."""
import ctypes
import os
import resource


def lock_down(memory: int = 2 * 1024 ** 3, cpu_s: int = 8) -> None:
    """No network from here on, and no more than this much memory and work."""
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    for what, limit in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_CPU, cpu_s),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (limit, limit))


def shut_out_files() -> None:
    """From here on this process opens, lists, makes and deletes no file at
    all (Landlock); what it has open, its pipes, still works."""
    libc = ctypes.CDLL(None, use_errno=True)
    version = libc.syscall(444, None, ctypes.c_size_t(0), 1)
    if version < 3:  # an older one lets a file be emptied
        raise OSError("Landlock is missing or too old")
    everything = ctypes.c_uint64((1 << (15 if version < 5 else 16)) - 1)  # every right to files this version knows
    rules = libc.syscall(444, ctypes.byref(everything), ctypes.c_size_t(8), 0)  # landlock_create_ruleset
    no_new_privs = 38
    if rules < 0 or libc.prctl(no_new_privs, 1, 0, 0, 0) or libc.syscall(446, rules, 0):  # landlock_restrict_self
        raise OSError(ctypes.get_errno(), "the files can't be shut out")
    os.close(rules)
