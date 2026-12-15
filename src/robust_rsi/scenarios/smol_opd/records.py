"""The OPD stage's JSON evidence and episode rows."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from robust_rsi.contracts.models import SCHEMA_VERSION


def read(path):
    return json.loads(path.read_bytes())


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


@contextmanager
def rows_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False,
                            mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def append(stream, row):
    stream.write(json.dumps({"schema_version": SCHEMA_VERSION, **row}, allow_nan=False, ensure_ascii=False) + "\n")
