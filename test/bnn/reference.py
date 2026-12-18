"""Only for numerical regression against the pinned source, never for training new fits."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
import zipfile


REVISION = "79070b35c2b66ea751ddb30c609b9267b3d6f991"


@contextmanager
def fixed_source():
    root = Path(__file__).resolve().parents[2]
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", REVISION, "Python"], cwd=root
    )
    with tempfile.TemporaryDirectory(prefix="nflow-") as tmp:
        with zipfile.ZipFile(BytesIO(archive)) as source:
            source.extractall(tmp)
        yield Path(tmp) / "Python"
