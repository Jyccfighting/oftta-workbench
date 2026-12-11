"""ASGI entry point."""
from contextlib import asynccontextmanager
from hashlib import sha256

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .domain.catalog import BACKEND
from .services.experiments import ExperimentService
from .storage.records import Records, record_path

FRONTEND = BACKEND.parent / "frontend"


def frontend_revision():
    digest = sha256()
    for path in sorted(FRONTEND.rglob("*")):
        if path.suffix not in {".js", ".css", ".html", ".svg"}:
            continue
        digest.update(path.relative_to(FRONTEND).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def create_app(path=None):
    @asynccontextmanager
    async def lifespan(app):
        records = Records(path if path is not None else record_path())
        records.initialize()
        records.recover_web()
        service = ExperimentService(records)
        app.state.records = records
        app.state.experiments = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="OFTTA", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError):
        return JSONResponse({"detail": str(exc.args[0])}, status_code=404)

    @app.get("/", include_in_schema=False)
    def index():
        page = (FRONTEND / "index.html").read_text(encoding="utf-8")
        prefix = f"/assets/{frontend_revision()}/"
        return HTMLResponse(page.replace("/assets/", prefix), headers={"Cache-Control": "no-cache"})

    app.mount("/assets/{revision}", StaticFiles(directory=FRONTEND), name="frontend")
    return app


app = create_app()
