"""Virtual Users API — the synthetic users prepared on this machine"""

from fastapi import APIRouter, HTTPException

from web.app.services.virtual_users import get_user, list_users

router = APIRouter(tags=["virtual-users"])


@router.get("/virtual-users")
async def get_virtual_users() -> list[dict]:
    return list_users()


@router.get("/virtual-users/{user}")
async def get_virtual_user(user: str) -> dict:
    record = get_user(user)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No prepared user named {user!r} on this machine")
    return record
