from __future__ import annotations

import sys
from collections import OrderedDict
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Any, Generator, Union

if sys.version_info[:2] >= (3, 11):
    from typing import Annotated
else:
    from typing_extensions import Annotated  # noqa: TCH002

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from gymnasium.wrappers import RecordVideo
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.common.agent import RandomAgent
from litrl.env.make import make
from litrl.env.typing import GymId, PettingZooId  # noqa: TCH001
from src.app_state import AppState
from src.huggingface.huggingface_client import HuggingFaceClient
from src.typing import BotResponseType, CpuConfig, GridResponseType


def stream_mp4(mp4_path: Path) -> StreamingResponse:
    def iter_file() -> Generator[bytes, Any, None]:
        with mp4_path.open(mode="rb") as env_file:
            yield from env_file

    return StreamingResponse(content=iter_file(), media_type="video/mp4")


MAX_GAMES = 64
GAME_ID_MAX_LENGTH = 64
_games: OrderedDict[str, AppState] = OrderedDict()
_games_lock = Lock()


def get_app_state(x_game_id: Annotated[str, Header(min_length=1, max_length=GAME_ID_MAX_LENGTH)]) -> AppState:
    """Return the game of the visitor named by the `X-Game-Id` header, starting one on their first request.

    Only the `MAX_GAMES` most recently played games are kept; an evicted visitor starts over on an empty board.
    """
    with _games_lock:
        if x_game_id in _games:
            _games.move_to_end(x_game_id)
        else:
            if len(_games) >= MAX_GAMES:
                evicted_id, _ = _games.popitem(last=False)
                logger.warning(f"{MAX_GAMES} games are in play, dropping the least recently played one: {evicted_id!r}")
            _games[x_game_id] = AppState()
        return _games[x_game_id]


def exclusive_game(
    app_state: Annotated[AppState, Depends(dependency=get_app_state)],
) -> Generator[AppState, None, None]:
    """Hand out the visitor's game for one change at a time; a bot's search can hold it for seconds."""
    if not app_state.lock.acquire(blocking=False):
        raise HTTPException(status.HTTP_409_CONFLICT, "the game is busy with another move")
    try:
        yield app_state
    finally:
        app_state.lock.release()


@cache
def get_hf_client() -> HuggingFaceClient:
    """Build the client once: creating it lists the model repo and downloads every environment's video."""
    return HuggingFaceClient()


def create_app() -> FastAPI:  # noqa: C901 # TODO move to routes
    app = FastAPI()

    @app.get("/")
    async def redirect_to_docs() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.post(path="/connect_four/play", response_model=GridResponseType)
    def endpoint_play(
        action: int,
        app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
    ) -> GridResponseType:
        if not app_state.is_legal(action):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"column {action} cannot be played")
        return app_state.step(action)

    @app.get(path="/connect_four/observe", response_model=GridResponseType)
    def endpoint_observe(
        app_state: Annotated[AppState, Depends(dependency=get_app_state)],
    ) -> GridResponseType:
        return app_state.observe()

    @app.post(path="/connect_four/bot_play", response_model=BotResponseType)
    def endpoint_bot_play(
        cpu_config: CpuConfig,
        app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
    ) -> BotResponseType:
        app_state.set_config(cpu_config)
        action = app_state.get_action()
        response = app_state.step(action)
        return BotResponseType(
            grid=response.grid,
            done=response.done,
            action=action,
        )

    @app.get(path="/connect_four/bot_progress", response_model=float)
    def endpoint_bot_progress(
        app_state: Annotated[AppState, Depends(dependency=get_app_state)],
    ) -> float:
        if isinstance(app_state.agent, MCTSAgent):
            if app_state.agent.mcts is None:
                return 1.0
            return float(app_state.agent.mcts.root.visits / app_state.agent.mcts.cfg.simulations)
        return 1.0

    @app.get(path="/connect_four/reset", response_model=GridResponseType)
    def endpoint_reset(
        app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
    ) -> GridResponseType:
        return app_state.reset()

    @app.get(path="/get_huggingface_video")
    def endpoint_get_huggingface_video(
        env_id: Union[GymId, PettingZooId],  # noqa: UP007
        hf_client: Annotated[HuggingFaceClient, Depends(dependency=get_hf_client)],
    ) -> StreamingResponse:
        return stream_mp4(mp4_path=hf_client.mp4_paths[env_id])

    @app.get(path="/get_env_video")
    def endpoint_get_env_video(
        env_id: GymId,
    ) -> StreamingResponse:
        env = make(id=env_id, render_mode="rgb_array")
        video_name = f"{env_id}-random-agent"
        env = RecordVideo(
            env=env,
            video_folder="tmp",
            episode_trigger=lambda _: True,
            name_prefix=video_name,
        )
        env.reset(seed=123)

        agent = RandomAgent[Any, Any]()
        terminated, truncated = False, False
        while not (terminated or truncated):
            action = agent.get_action(env=env)  # type: ignore[arg-type]
            _, _, terminated, truncated, _ = env.step(action=action)
        video_folder = Path(env.video_folder)
        env.close()  # writes the recording to disk
        return stream_mp4(mp4_path=video_folder.joinpath(f"{video_name}-episode-0.mp4"))

    @app.exception_handler(exc_class_or_status_code=RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        logger.debug(f"url: {request.url}")
        if hasattr(request, "_body"):
            logger.debug(f"body: {request._body.decode()}")  # noqa: SLF001
        logger.debug(f"header: {request.headers}")
        logger.error(f"{request}: {exc}")
        exc_str = str(exc).replace("\n", " ").replace("   ", " ")
        content = {"status_code": 10422, "message": exc_str, "data": None}
        return JSONResponse(content=content, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)

    app.add_middleware(
        middleware_class=CORSMiddleware,
        allow_origins="*",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app
