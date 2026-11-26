from fastapi import APIRouter

from app.schemas.mcp import MCPServerRead
from app.services.mcp import mcp_manager

router = APIRouter(
    prefix="/mcp",
    tags=["MCP"],
)


@router.get("/servers", response_model=list[MCPServerRead])
def list_mcp_servers() -> list[MCPServerRead]:
    return mcp_manager.list_servers()
