"""HTTP API entry point and application factory."""

from .app import create_app


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, reload=False)


__all__ = ["create_app", "main"]
