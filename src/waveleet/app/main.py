"""FastAPI application entrypoint."""

from fastapi import FastAPI

from waveleet import __version__

app = FastAPI(title="Waveleet", version=__version__)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}
