"""Fetches model weights from the GitHub Release the first time they are needed."""
import os
import shutil
import urllib.request

BASE_URL = os.environ.get("ASHSAFE_WEIGHTS_URL", "https://github.com/RichelleMarvela/ASH-SAFE/releases/download/demo-v1")


def ensure_weights(spec):
    path = spec["path"]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    url = f"{BASE_URL}/{spec['asset']}"
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(part, path)
    except Exception as e:
        part.unlink(missing_ok=True)
        raise FileNotFoundError(f"could not download {url} ({type(e).__name__}: {e})") from e
    return path
