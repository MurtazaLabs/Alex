"""API route registration."""

from .health import router as health_router
from .pairs import router as pairs_router
from .users import router as users_router
from .watchlist import router as watchlist_router
from .auth import router as auth_router
from .advisor import router as advisor_router
from .alex import router as alex_router
from .execution import router as execution_router
from .instruments import router as instruments_router
from .foundations import router as foundations_router
from .tasks import router as tasks_router

__all__ = [
    "health_router", "pairs_router", "users_router",
    "watchlist_router", "auth_router", "advisor_router", "alex_router",
    "execution_router", "instruments_router", "foundations_router",
    "tasks_router",
]
