# read-restart-result-v19: print the v1.9 restart
# helper's result log from the agent folder. Read-only.
import os
import sys

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
RESULT = os.path.join(AGENT_DIR, "restart-v19-result.txt")


def main():
    print("=== RESTART-V19 RESULT FILE ===", flush=True)
    try:
        with open(RESULT, encoding="utf-8", errors="replace") as f:
            print(f.read(), flush=True)
    except OSError as e:
        print("READ FAILED: %r" % (e,), flush=True)
        return 1
    print("=== END RESULT FILE ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
