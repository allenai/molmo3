"""Downloads from Google Drive, which serves an HTML error page in place of a file it refuses"""
from typing import Dict


def drive_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&confirm=t"


def check_drive_downloads(paths: Dict[str, str]):
    """Raise if any downloaded file is Google Drive's error page rather than the file"""
    for name, path in paths.items():
        with open(path, "rb") as f:
            head = f.read(512)
        if head.lstrip().lower().startswith(b"<!doctype html"):
            reason = "its download quota is exceeded" if b"Quota exceeded" in head else "it sent an error page"
            raise RuntimeError(
                f"Google Drive refused {name} ({path}): {reason}. This usually clears within a day; "
                f"clear the HF datasets download cache for it and try again later")
