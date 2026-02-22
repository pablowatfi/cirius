from __future__ import annotations

from typing import Optional

from fastapi import FastAPI

from registry_service.api import build_router, router
from registry_service.storage import RegistryStorage


def create_app(storage: Optional[RegistryStorage] = None) -> FastAPI:
    application = FastAPI(title="registry_service", version="1.0.0")
    if storage is None:
        application.include_router(router)
    else:
        application.include_router(build_router(storage))
    return application


app = create_app()
