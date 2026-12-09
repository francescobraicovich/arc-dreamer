"""One interpreter worker: `python -m arc3_dreamer.interp_worker [preset]`, driven over stdin/stdout by
`interp_pool.InterpreterPool`. It imports numpy and arc3's DSL only (about 70 MB), never torch: a worker started with
multiprocessing's spawn re-imports the parent's main module, which loads torch into every worker.

Protocol: pickled (command, argument) in, pickled ("ok", value) or ("error", traceback) out. Anything the DSL prints
goes to stderr, so stdout carries only replies.
"""
import os
import pickle
import sys
import traceback


def main():
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer
    from arc3_dreamer.interp_pool import Slice
    state = Slice(sys.argv[1] if len(sys.argv) > 1 else "default")
    while True:
        try:
            command, arg = pickle.load(requests)
        except EOFError:
            return
        if command == "close":
            return
        try:
            reply = ("ok", getattr(state, command)(arg))
        except Exception:
            reply = ("error", traceback.format_exc())
        pickle.dump(reply, replies, protocol=pickle.HIGHEST_PROTOCOL)
        replies.flush()


if __name__ == "__main__":
    main()
