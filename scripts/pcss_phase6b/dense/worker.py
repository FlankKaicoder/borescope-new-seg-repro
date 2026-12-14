"""Opt-in wrapper around the original gated engine. No implicit stage or slot."""
from .adapter import installed


def main():
    from scripts.pcss_phase6b.engine import worker
    with installed(worker=worker):
        worker.main()


if __name__ == "__main__":
    main()
