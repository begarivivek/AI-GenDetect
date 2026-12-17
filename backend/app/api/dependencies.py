"""
Common dependencies for API routes
"""

from fastapi import Header, HTTPException, Depends
from typing import Optional
import os

async def verify_api_key(api_key: Optional[str] = Header(None, alias="X-API-Key")):
    """
    Optional API key verification (can be enabled later)
    """
    # For now, just pass through
    # Later, you can add API key validation
    return True

async def get_pagination_params(
    skip: int = 0,
    limit: int = 100
):
    """
    Common pagination parameters
    """
    return {"skip": skip, "limit": min(limit, 1000)}