from __future__ import annotations

import argparse
import html
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .selfplay import GAME_MODE_BY_NAME, HUMAN_AGENT_ID, RANDOM_AGENT_ID, SEAT_NAMES, SelfPlayService
from .utils import configure_logging


DEFAULT_GUI_GAME_MODE_NAME = "hanchan"
GAME_MODE_OPTIONS = [
    {"value": "hanchan", "label": "半庄战"},
    {"value": "tonpu", "label": "东风战"},
    {"value": "ikkyoku", "label": "一局战"},
]


class MahjongGUIHandler(BaseHTTPRequestHandler):
    server_version = "MahjongSelfPlayGUI/0.1"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(self.server.app.render_index_html())
            return
        if parsed.path == "/api/checkpoints":
            self._send_json(
                {
                    "options": self.server.app.service.checkpoint_options(),
                    "default_players": self.server.app.service.default_agent_selection(),
                }
            )
            return
        if parsed.path.startswith("/viewer/"):
            simulation_id = parsed.path.split("/", 2)[-1]
            record = self.server.app.service.simulations.get(simulation_id)
            if record is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown simulation id: {simulation_id}")
                return
            viewer_doc = self.server.app.render_viewer_document(record.viewer_html)
            self._send_html(viewer_doc)
            return
        if parsed.path.startswith("/api/simulations/") and parsed.path.endswith("/log"):
            simulation_id = parsed.path.split("/")[3]
            record = self.server.app.service.simulations.get(simulation_id)
            if record is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown simulation id: {simulation_id}")
                return
            if record.perspective is None:
                self._send_json(record.mjai_log)
            else:
                self._send_json(
                    self.server.app.service._masked_events_for_player(
                        record.mjai_log,
                        player_id=record.perspective,
                        start_offset=0,
                    )
                )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/simulate", "/api/interactive/start", "/api/interactive/action", "/api/interactive/step"}:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")
            return

        try:
            payload = self._read_json_body()
        except json.JSONDecodeError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
            return

        if parsed.path == "/api/simulate":
            self._handle_simulate(payload)
            return
        if parsed.path == "/api/interactive/start":
            self._handle_interactive_start(payload)
            return
        if parsed.path == "/api/interactive/step":
            self._handle_interactive_step(payload)
            return
        self._handle_interactive_action(payload)

    def _read_json_body(self) -> dict:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if not isinstance(payload, dict):
            raise json.JSONDecodeError("Expected JSON object", raw_body.decode("utf-8", errors="replace"), 0)
        return payload

    def _validate_players(self, payload: dict) -> list[str] | None:
        players = payload.get("players")
        if not isinstance(players, list) or len(players) != 4 or not all(isinstance(p, str) for p in players):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "players 必须是四个字符串")
            return None
        return players

    def _validate_seed(self, payload: dict):
        seed = payload.get("seed")
        if seed in ("", None):
            return None
        if not isinstance(seed, int):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "种子必须是整数或空")
            return False
        return seed

    def _validate_game_mode(self, payload: dict) -> str | None:
        game_mode = payload.get("game_mode", DEFAULT_GUI_GAME_MODE_NAME)
        if game_mode in ("", None):
            game_mode = DEFAULT_GUI_GAME_MODE_NAME
        if not isinstance(game_mode, str) or game_mode not in GAME_MODE_BY_NAME:
            choices = "、".join(option["value"] for option in GAME_MODE_OPTIONS)
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"game_mode 必须是以下之一：{choices}")
            return None
        return game_mode

    def _handle_simulate(self, payload: dict) -> None:
        players = self._validate_players(payload)
        if players is None:
            return
        if any(player == HUMAN_AGENT_ID for player in players):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "真人玩家只支持我来打模式")
            return
        seed = self._validate_seed(payload)
        if seed is False:
            return
        game_mode = self._validate_game_mode(payload)
        if game_mode is None:
            return

        if not self.server.app.simulation_lock.acquire(blocking=False):
            self._send_error_json(HTTPStatus.CONFLICT, "A simulation is already running")
            return
        try:
            record = self.server.app.service.run_match(players, seed=seed, game_mode=game_mode)
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive runtime path
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"对局失败：{exc}")
            return
        finally:
            self.server.app.simulation_lock.release()

        self._send_json(
            {
                "simulation": record.to_summary(),
                "viewer_url": f"/viewer/{record.simulation_id}",
                "log_url": f"/api/simulations/{record.simulation_id}/log",
            }
        )

    def _handle_interactive_start(self, payload: dict) -> None:
        players = self._validate_players(payload)
        if players is None:
            return
        seed = self._validate_seed(payload)
        if seed is False:
            return
        game_mode = self._validate_game_mode(payload)
        if game_mode is None:
            return
        human_seat = payload.get("human_seat", 0)
        if not isinstance(human_seat, int):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "human_seat 必须是整数")
            return

        if not self.server.app.simulation_lock.acquire(blocking=False):
            self._send_error_json(HTTPStatus.CONFLICT, "A simulation is already running")
            return
        try:
            state = self.server.app.service.start_interactive_match(
                players,
                human_seat=human_seat,
                seed=seed,
                game_mode=game_mode,
            )
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive runtime path
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"我来打对局失败：{exc}")
            return
        finally:
            self.server.app.simulation_lock.release()
        self._send_interactive_state(state, include_viewer_html=True)

    def _handle_interactive_action(self, payload: dict) -> None:
        match_id = payload.get("match_id")
        action_index = payload.get("action_index")
        if not isinstance(match_id, str) or not match_id:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "缺少 match_id")
            return
        if not isinstance(action_index, int):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "action_index 必须是整数")
            return

        if not self.server.app.simulation_lock.acquire(blocking=False):
            self._send_error_json(HTTPStatus.CONFLICT, "A simulation is already running")
            return
        try:
            state = self.server.app.service.submit_interactive_action(match_id, action_index)
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive runtime path
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"动作执行失败：{exc}")
            return
        finally:
            self.server.app.simulation_lock.release()
        self._send_interactive_state(state, include_viewer_html=False)

    def _handle_interactive_step(self, payload: dict) -> None:
        match_id = payload.get("match_id")
        if not isinstance(match_id, str) or not match_id:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "缺少 match_id")
            return

        if not self.server.app.simulation_lock.acquire(blocking=False):
            self._send_error_json(HTTPStatus.CONFLICT, "A simulation is already running")
            return
        try:
            state = self.server.app.service.step_interactive_match(match_id)
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive runtime path
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Step 执行失败：{exc}")
            return
        finally:
            self.server.app.simulation_lock.release()
        self._send_interactive_state(state, include_viewer_html=False)

    def _send_interactive_state(self, state: dict, include_viewer_html: bool = True) -> None:
        payload = dict(state)
        if include_viewer_html:
            payload["viewer_html"] = self.server.app.render_viewer_document(payload["viewer_html"])
        else:
            payload.pop("viewer_html", None)
        simulation = payload.get("simulation")
        if isinstance(simulation, dict):
            simulation_id = simulation["simulation_id"]
            payload["viewer_url"] = f"/viewer/{simulation_id}"
            payload["log_url"] = f"/api/simulations/{simulation_id}/log"
        self._send_json(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _send_html(self, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


class MahjongGUIHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address, RequestHandlerClass, app):  # noqa: N803
        super().__init__(server_address, RequestHandlerClass)
        self.app = app


class MahjongGUIApp:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.service = SelfPlayService(repo_root=repo_root)
        self.simulation_lock = threading.Lock()

    def render_index_html(self) -> str:
        options = self.service.checkpoint_options()
        default_players = self.service.default_agent_selection()
        options_json = json.dumps(options, ensure_ascii=False)
        default_json = json.dumps(default_players, ensure_ascii=False)
        game_mode_options_json = json.dumps(GAME_MODE_OPTIONS, ensure_ascii=False)
        default_game_mode_json = json.dumps(DEFAULT_GUI_GAME_MODE_NAME)
        random_value_json = json.dumps(RANDOM_AGENT_ID)
        human_value_json = json.dumps(HUMAN_AGENT_ID)
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>麻将自战 GUI</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f1115;
      --panel: #171b22;
      --panel-2: #1e242d;
      --line: #2d3541;
      --text: #e7ecf2;
      --muted: #97a3b3;
      --accent: #4ea1ff;
      --accent-2: #79bcff;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; min-height: 100vh; font-family: Inter, ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text); }}
    .app {{ height: 100vh; min-height: 0; overflow: hidden; }}
    .toolbar {{ display: grid; grid-template-columns: 300px minmax(0, 1fr); height: 100vh; min-height: 0; background: var(--bg); overflow: hidden; }}
    .controls {{ height: 100vh; min-height: 0; padding: 14px; border-right: 1px solid var(--line); background: var(--panel); overflow: auto; }}
    .viewer-shell {{ display: grid; grid-template-rows: auto minmax(0, 1fr); height: 100vh; min-height: 0; min-width: 0; overflow: hidden; }}
    .summary {{ padding: 10px 14px; border-bottom: 1px solid var(--line); background: var(--panel); display: grid; gap: 8px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
    .summary-item {{ background: var(--panel-2); border: 1px solid var(--line); padding: 10px; min-height: 60px; }}
    .summary-label {{ color: var(--muted); font-size: 11px; margin-bottom: 4px; }}
    .summary-value {{ font-size: 16px; }}
    .viewer-frame {{ position: absolute; inset: 0; width: 100%; height: 100%; border: 0; background: #0b0d11; }}
    .viewer-wrap {{ position: relative; min-height: 0; height: 100%; background: #0b0d11; }}
    h1 {{ margin: 0 0 10px; font-size: 17px; font-weight: 600; }}
    .field {{ display: grid; gap: 6px; margin-bottom: 10px; }}
    .field label {{ font-size: 12px; color: var(--muted); }}
    .mode-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    button.active {{ border-color: var(--accent); color: var(--accent-2); }}
    [hidden] {{ display: none !important; }}
    .seed-row {{ display: grid; grid-template-columns: 1fr auto auto; gap: 8px; }}
    input, select, button, a.action-link {{ border-radius: 6px; border: 1px solid var(--line); background: var(--panel-2); color: var(--text); font: inherit; }}
    input, select {{ padding: 10px 12px; width: 100%; }}
    button, a.action-link {{ padding: 10px 12px; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; justify-content: center; }}
    button.primary {{ background: var(--accent); color: #07131f; border-color: var(--accent); font-weight: 600; }}
    button.secondary {{ background: var(--panel-2); color: var(--text); }}
    button:disabled {{ opacity: 0.6; cursor: wait; }}
    .seat-grid {{ display: grid; gap: 8px; margin-bottom: 12px; }}
    .seat-row {{ display: grid; grid-template-columns: 64px 1fr; align-items: center; gap: 8px; }}
    .seat-label {{ color: var(--muted); font-size: 12px; }}
    .actions {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
    .human-actions {{ border-top: 1px solid var(--line); padding-top: 10px; margin-top: 10px; display: grid; gap: 8px; }}
    .human-actions-title, .public-actions-title {{ color: var(--muted); font-size: 12px; }}
    .public-actions {{ border-top: 1px solid var(--line); padding-top: 10px; margin-top: 10px; display: grid; gap: 6px; }}
    .public-action-list {{ display: grid; gap: 5px; max-height: 128px; overflow: auto; }}
    .public-action-item {{ border: 1px solid var(--line); border-radius: 6px; background: var(--panel-2); padding: 6px 8px; font-size: 12px; line-height: 1.25; }}
    .action-list {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
    .action-btn {{ min-height: 44px; justify-content: flex-start; text-align: left; overflow-wrap: anywhere; }}
    .status {{ min-height: 20px; color: var(--muted); font-size: 13px; }}
    .meta {{ display: grid; gap: 6px; color: var(--muted); font-size: 12px; }}
    .rounds {{ white-space: pre-wrap; line-height: 1.3; max-height: 56px; overflow: auto; color: var(--muted); font-size: 12px; }}
    .viewer-empty {{ position: absolute; inset: 0; display: grid; place-items: center; color: var(--muted); background: #0b0d11; }}
    .footer-actions {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
    @media (max-width: 1100px) {{
      .app {{ height: auto; min-height: 100vh; overflow: visible; }}
      .toolbar {{ grid-template-columns: 1fr; height: auto; min-height: 100vh; overflow: visible; }}
      .controls {{ height: auto; max-height: none; border-right: 0; border-bottom: 1px solid var(--line); }}
      .viewer-shell {{ height: calc(100vh - 280px); min-height: 520px; }}
      .summary-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <div class="toolbar">
      <div class="controls">
        <h1>日麻自战 GUI</h1>
        <div class="field">
          <label>模式</label>
          <div class="mode-row">
            <button id="selfplay-mode-btn" class="secondary active" type="button">自战</button>
            <button id="human-mode-btn" class="secondary" type="button">我来打</button>
          </div>
        </div>
        <div class="field">
          <label>局制</label>
          <select id="game-mode-select"></select>
        </div>
        <div class="field">
          <label>种子</label>
          <div class="seed-row">
            <input id="seed-input" type="number" step="1" />
            <button id="random-seed-btn" class="secondary" type="button">随机种子</button>
            <button id="copy-east-btn" class="secondary" type="button">复制东家</button>
          </div>
        </div>
        <div class="field" id="human-seat-field" hidden>
          <label>你的座位</label>
          <select id="human-seat-select"></select>
        </div>
        <div class="seat-grid" id="seat-grid"></div>
        <div class="actions">
          <button id="run-btn" class="primary" type="button">开始对局</button>
          <button id="random-all-btn" class="secondary" type="button">全部随机</button>
        </div>
        <div class="human-actions" id="human-actions" hidden>
          <div class="human-actions-title" id="human-actions-title">轮到你</div>
          <div class="action-list" id="action-list"></div>
        </div>
        <div class="public-actions" id="public-actions" hidden>
          <div class="public-actions-title">最近公开动作</div>
          <div class="public-action-list" id="public-action-list"></div>
        </div>
        <div class="status" id="status">准备就绪。</div>
        <div class="meta">
          <div id="mode-meta">模式：四个智能体自战。</div>
          <div id="viewer-meta">视角：自战为全局视角；我来打时为你的座位视角。</div>
          <div id="privacy-meta">我来打模式会隐藏对手手牌和暗摸。</div>
        </div>
      </div>
      <div class="viewer-shell">
        <div class="summary">
          <div class="summary-grid">
            <div class="summary-item"><div class="summary-label">对局</div><div class="summary-value" id="sim-id">-</div></div>
            <div class="summary-item"><div class="summary-label">种子</div><div class="summary-value" id="sim-seed">-</div></div>
            <div class="summary-item"><div class="summary-label">点数</div><div class="summary-value" id="sim-scores">-</div></div>
            <div class="summary-item"><div class="summary-label">顺位</div><div class="summary-value" id="sim-ranks">-</div></div>
          </div>
          <div class="summary-grid">
            <div class="summary-item"><div class="summary-label">步数</div><div class="summary-value" id="sim-steps">-</div></div>
            <div class="summary-item"><div class="summary-label">事件数</div><div class="summary-value" id="sim-events">-</div></div>
            <div class="summary-item"><div class="summary-label">可见状态回退</div><div class="summary-value" id="sim-visible-failures">-</div></div>
            <div class="summary-item"><div class="summary-label">随机回退动作</div><div class="summary-value" id="sim-random-fallbacks">-</div></div>
          </div>
          <div class="footer-actions">
            <a id="viewer-link" class="action-link" href="#" target="_blank" rel="noreferrer">单独打开回放</a>
            <a id="log-link" class="action-link" href="#" target="_blank" rel="noreferrer">打开 MJAI 日志</a>
          </div>
          <div class="rounds" id="rounds">还没有对局。</div>
        </div>
        <div class="viewer-wrap">
          <iframe id="viewer-frame" class="viewer-frame" title="麻将回放视图"></iframe>
          <div id="viewer-empty" class="viewer-empty">开始对局后加载回放。</div>
        </div>
      </div>
    </div>
  </div>
  <script>
    const CHECKPOINT_OPTIONS = {options_json};
    const DEFAULT_PLAYERS = {default_json};
    const GAME_MODE_OPTIONS = {game_mode_options_json};
    const DEFAULT_GAME_MODE = {default_game_mode_json};
    const RANDOM_AGENT_ID = {random_value_json};
    const HUMAN_AGENT_ID = {human_value_json};
    const SEAT_NAMES = {json.dumps(SEAT_NAMES)};
    const SEAT_LABELS = ["东家", "南家", "西家", "北家"];

    const seatGrid = document.getElementById('seat-grid');
    const statusEl = document.getElementById('status');
    const viewerFrame = document.getElementById('viewer-frame');
    let viewerHasDocument = false;
    let activeViewerEventCount = 0;
    const viewerEmpty = document.getElementById('viewer-empty');
    const runBtn = document.getElementById('run-btn');
    const seedInput = document.getElementById('seed-input');
    const gameModeSelect = document.getElementById('game-mode-select');
    const viewerLink = document.getElementById('viewer-link');
    const logLink = document.getElementById('log-link');
    const selfplayModeBtn = document.getElementById('selfplay-mode-btn');
    const humanModeBtn = document.getElementById('human-mode-btn');
    const humanSeatField = document.getElementById('human-seat-field');
    const humanSeatSelect = document.getElementById('human-seat-select');
    const humanActions = document.getElementById('human-actions');
    const humanActionsTitle = document.getElementById('human-actions-title');
    const actionList = document.getElementById('action-list');
    const publicActions = document.getElementById('public-actions');
    const publicActionList = document.getElementById('public-action-list');
    const modeMeta = document.getElementById('mode-meta');

    const seatSelects = [];
    let activeMode = 'selfplay';
    let activeMatchId = null;
    let activeCanStep = false;
    let interactiveStepInFlight = false;

    function makeOption(option, selectedValue) {{
      const el = document.createElement('option');
      el.value = option.value;
      el.textContent = option.label;
      el.selected = option.value === selectedValue;
      return el;
    }}

    function buildGameModeControl() {{
      gameModeSelect.innerHTML = '';
      GAME_MODE_OPTIONS.forEach((option) => {{
        gameModeSelect.appendChild(makeOption(option, DEFAULT_GAME_MODE));
      }});
    }}

    function gameModeLabel(value = gameModeSelect.value) {{
      const option = GAME_MODE_OPTIONS.find((item) => item.value === value);
      return option ? option.label : value;
    }}

    function buildHumanSeatControl() {{
      humanSeatSelect.innerHTML = '';
      SEAT_NAMES.forEach((seatName, idx) => {{
        const option = document.createElement('option');
        option.value = String(idx);
        option.textContent = SEAT_LABELS[idx];
        humanSeatSelect.appendChild(option);
      }});
    }}

    function buildSeatControls() {{
      seatGrid.innerHTML = '';
      seatSelects.length = 0;
      SEAT_NAMES.forEach((seatName, idx) => {{
        const row = document.createElement('div');
        row.className = 'seat-row';

        const label = document.createElement('div');
        label.className = 'seat-label';
        label.textContent = SEAT_LABELS[idx];

        const select = document.createElement('select');
        CHECKPOINT_OPTIONS.forEach((option) => {{
          select.appendChild(makeOption(option, DEFAULT_PLAYERS[idx]));
        }});
        row.appendChild(label);
        row.appendChild(select);
        seatGrid.appendChild(row);
        seatSelects.push(select);
      }});
      refreshModeControls();
    }}

    function generateSeed() {{
      const maxSeed = 2147483647;
      if (window.crypto && window.crypto.getRandomValues) {{
        const values = new Uint32Array(1);
        window.crypto.getRandomValues(values);
        return values[0] % maxSeed;
      }}
      return Math.floor(Math.random() * maxSeed);
    }}

    function setRandomSeed(options = {{}}) {{
      const seed = generateSeed();
      seedInput.value = String(seed);
      if (options.announce !== false) {{
        statusEl.textContent = `已生成随机种子：${{seed}}`;
      }}
      return seed;
    }}

    function selectedPlayers() {{
      const players = seatSelects.map((select) => select.value);
      if (activeMode === 'human') {{
        players[Number(humanSeatSelect.value)] = HUMAN_AGENT_ID;
      }}
      return players;
    }}

    function refreshModeControls() {{
      const humanSeat = Number(humanSeatSelect.value || 0);
      const isHumanMode = activeMode === 'human';
      selfplayModeBtn.classList.toggle('active', !isHumanMode);
      humanModeBtn.classList.toggle('active', isHumanMode);
      humanSeatField.hidden = !isHumanMode;
      humanActions.hidden = !isHumanMode || actionList.childElementCount === 0;
      publicActions.hidden = !isHumanMode || publicActionList.childElementCount === 0;
      runBtn.textContent = isHumanMode ? '开始我来打' : '开始对局';
      const modeLabel = gameModeLabel();
      modeMeta.textContent = isHumanMode
        ? `模式：${{modeLabel}}，你坐 ${{SEAT_LABELS[humanSeat]}}，其他座位由智能体代打。`
        : `模式：${{modeLabel}}，四个智能体自战。`;
      seatSelects.forEach((select, idx) => {{
        select.disabled = isHumanMode && idx === humanSeat;
      }});
    }}

    function setMode(mode) {{
      activeMode = mode;
      activeMatchId = null;
      activeCanStep = false;
      interactiveStepInFlight = false;
      renderActions([]);
      renderPublicActions([]);
      statusEl.textContent = mode === 'human' ? '我来打模式已就绪。' : '准备就绪。';
      refreshModeControls();
    }}

    function setSummary(sim) {{
      document.getElementById('sim-id').textContent = sim.simulation_id;
      document.getElementById('sim-seed').textContent = String(sim.seed);
      document.getElementById('sim-scores').textContent = sim.final_scores.join(' / ');
      document.getElementById('sim-ranks').textContent = sim.final_ranks.join(' / ');
      document.getElementById('sim-steps').textContent = String(sim.step_count);
      document.getElementById('sim-events').textContent = String(sim.event_count);
      document.getElementById('sim-visible-failures').textContent = sim.visible_state_failures.join(' / ');
      document.getElementById('sim-random-fallbacks').textContent = String(sim.random_action_fallbacks);
      const rounds = (sim.rounds || []).map((round) => {{
        return `${{round.round_idx + 1}}. ${{round.bakaze}}${{round.kyoku}} 本场=${{round.honba}} 亲家=${{round.oya}} 点数=${{(round.scores || []).join('/') }}`;
      }});
      document.getElementById('rounds').textContent = rounds.length ? rounds.join('\\n') : '暂无局摘要。';
      renderPublicActions([]);
    }}

    function setInteractiveSummary(state) {{
      document.getElementById('sim-id').textContent = state.done && state.simulation ? state.simulation.simulation_id : state.match_id;
      document.getElementById('sim-seed').textContent = String(state.seed);
      document.getElementById('sim-scores').textContent = state.final_scores ? state.final_scores.join(' / ') : '-';
      document.getElementById('sim-ranks').textContent = state.final_ranks ? state.final_ranks.join(' / ') : '-';
      document.getElementById('sim-steps').textContent = String(state.step_count);
      document.getElementById('sim-events').textContent = String(state.event_count);
      document.getElementById('sim-visible-failures').textContent = state.visible_state_failures.join(' / ');
      document.getElementById('sim-random-fallbacks').textContent = String(state.random_action_fallbacks);
      if (state.done && state.simulation) {{
        const rounds = (state.simulation.rounds || []).map((round) => {{
          return `${{round.round_idx + 1}}. ${{round.bakaze}}${{round.kyoku}} 本场=${{round.honba}} 亲家=${{round.oya}} 点数=${{(round.scores || []).join('/') }}`;
        }});
        document.getElementById('rounds').textContent = rounds.length ? rounds.join('\\n') : '暂无局摘要。';
      }} else {{
        document.getElementById('rounds').textContent = `你坐 ${{state.human_seat_name}}。对手手牌已隐藏。`;
      }}
    }}

    function resetViewerFrame() {{
      viewerFrame.onload = null;
      viewerFrame.removeAttribute('src');
      viewerFrame.removeAttribute('srcdoc');
      viewerHasDocument = false;
      activeViewerEventCount = 0;
    }}

    function showViewerDocument(html, viewerEvents = []) {{
      viewerFrame.removeAttribute('src');
      viewerFrame.srcdoc = html;
      viewerHasDocument = true;
      activeViewerEventCount = viewerEvents.length;
      viewerEmpty.style.display = 'none';
    }}

    function appendViewerEvents(viewerEvents) {{
      if (!viewerHasDocument || !Array.isArray(viewerEvents)) {{
        return false;
      }}
      if (viewerEvents.length < activeViewerEventCount) {{
        return false;
      }}
      const newEvents = viewerEvents.slice(activeViewerEventCount);
      activeViewerEventCount = viewerEvents.length;
      if (newEvents.length === 0) {{
        return true;
      }}
      viewerFrame.contentWindow.postMessage({{
        type: 'mahjong-viewer-append',
        events: newEvents,
      }}, '*');
      viewerEmpty.style.display = 'none';
      return true;
    }}

    function renderActions(actions) {{
      actionList.innerHTML = '';
      actions.forEach((action) => {{
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'secondary action-btn';
        button.textContent = action.label;
        button.addEventListener('click', () => submitHumanAction(action.index));
        actionList.appendChild(button);
      }});
      humanActions.hidden = activeMode !== 'human' || actions.length === 0;
    }}

    function setActionButtonsDisabled(disabled) {{
      Array.from(actionList.querySelectorAll('button')).forEach((button) => {{
        button.disabled = disabled;
      }});
    }}

    function setSimulatorStepState(state) {{
      const canStep = activeMode === 'human' && state && !state.done && state.can_step;
      activeCanStep = Boolean(canStep);
    }}

    function renderPublicActions(actions) {{
      publicActionList.innerHTML = '';
      (actions || []).forEach((label) => {{
        const item = document.createElement('div');
        item.className = 'public-action-item';
        item.textContent = label;
        publicActionList.appendChild(item);
      }});
      publicActions.hidden = activeMode !== 'human' || publicActionList.childElementCount === 0;
    }}

    function setInteractiveState(state) {{
      const isNewViewer = activeMatchId !== state.match_id || !viewerHasDocument;
      activeMatchId = state.match_id;
      setInteractiveSummary(state);
      renderPublicActions(state.recent_public_actions || []);
      if (isNewViewer && state.viewer_html) {{
        showViewerDocument(state.viewer_html, state.viewer_events || []);
      }} else if (!appendViewerEvents(state.viewer_events || [])) {{
        if (state.viewer_html) {{
          showViewerDocument(state.viewer_html, state.viewer_events || []);
        }}
      }}
      setSimulatorStepState(state);
      if (state.done) {{
        renderActions([]);
        statusEl.textContent = '我来打对局结束。';
        if (state.viewer_url) {{ viewerLink.href = state.viewer_url; }}
        if (state.log_url) {{ logLink.href = state.log_url; }}
      }} else {{
        humanActionsTitle.textContent = `轮到你（${{state.human_seat_name}}）`;
        renderActions(state.legal_actions || []);
        viewerLink.href = '#';
        logLink.href = '#';
        statusEl.textContent = state.legal_actions.length ? '请选择动作。' : '智能体待行动。';
      }}
    }}

    async function runSimulation() {{
      const rawSeed = seedInput.value.trim();
      const seed = rawSeed === '' ? null : Number(rawSeed);
      if (rawSeed !== '' && !Number.isInteger(seed)) {{
        statusEl.textContent = '种子必须是整数。';
        return;
      }}

      const payload = {{
        players: selectedPlayers(),
        seed,
        game_mode: gameModeSelect.value,
      }};

      runBtn.disabled = true;
      statusEl.textContent = '对局运行中...';
      try {{
        const response = await fetch('/api/simulate', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(payload),
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || `HTTP ${{response.status}}`);
        }}
          setSummary(data.simulation);
        resetViewerFrame();
        viewerFrame.removeAttribute('srcdoc');
        viewerFrame.src = `${{data.viewer_url}}?t=${{Date.now()}}`;
        viewerHasDocument = true;
        viewerLink.href = data.viewer_url;
        viewerEmpty.style.display = 'none';
        logLink.href = data.log_url;
        statusEl.textContent = '对局完成。';
      }} catch (error) {{
        statusEl.textContent = `对局失败：${{error.message}}`;
      }} finally {{
        runBtn.disabled = false;
      }}
    }}

    async function startInteractiveMatch() {{
      const rawSeed = seedInput.value.trim();
      const seed = rawSeed === '' ? null : Number(rawSeed);
      if (rawSeed !== '' && !Number.isInteger(seed)) {{
        statusEl.textContent = '种子必须是整数。';
        return;
      }}

      const payload = {{
        players: selectedPlayers(),
        human_seat: Number(humanSeatSelect.value),
        seed,
        game_mode: gameModeSelect.value,
      }};

      runBtn.disabled = true;
      activeCanStep = false;
      interactiveStepInFlight = false;
      resetViewerFrame();
      renderActions([]);
      renderPublicActions([]);
      statusEl.textContent = '正在开始我来打对局...';
      try {{
        const response = await fetch('/api/interactive/start', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(payload),
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || `HTTP ${{response.status}}`);
        }}
        setInteractiveState(data);
      }} catch (error) {{
        statusEl.textContent = `我来打失败：${{error.message}}`;
      }} finally {{
        runBtn.disabled = false;
      }}
    }}

    async function submitHumanAction(actionIndex) {{
      if (!activeMatchId) {{
        statusEl.textContent = '请先开始我来打对局。';
        return;
      }}
      runBtn.disabled = true;
      setActionButtonsDisabled(true);
      statusEl.textContent = '正在执行动作...';
      try {{
        const response = await fetch('/api/interactive/action', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ match_id: activeMatchId, action_index: actionIndex }}),
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || `HTTP ${{response.status}}`);
        }}
        setInteractiveState(data);
      }} catch (error) {{
        statusEl.textContent = `动作失败：${{error.message}}`;
        setActionButtonsDisabled(false);
      }} finally {{
        runBtn.disabled = false;
      }}
    }}

    async function stepInteractiveMatch() {{
      if (!activeMatchId || !activeCanStep || interactiveStepInFlight) {{
        return;
      }}
      interactiveStepInFlight = true;
      runBtn.disabled = true;
      setActionButtonsDisabled(true);
      statusEl.textContent = '正在推进智能体动作...';
      try {{
        const response = await fetch('/api/interactive/step', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ match_id: activeMatchId }}),
        }});
        const data = await response.json();
        if (!response.ok) {{
          throw new Error(data.error || `HTTP ${{response.status}}`);
        }}
        setInteractiveState(data);
      }} catch (error) {{
        statusEl.textContent = `Step 失败：${{error.message}}`;
      }} finally {{
        interactiveStepInFlight = false;
        runBtn.disabled = false;
      }}
    }}

    window.mahjongInteractiveStep = stepInteractiveMatch;

    document.getElementById('random-seed-btn').addEventListener('click', setRandomSeed);
    document.getElementById('copy-east-btn').addEventListener('click', () => {{
      const eastValue = seatSelects[0].value;
      seatSelects.forEach((select) => {{ select.value = eastValue; }});
    }});
    document.getElementById('random-all-btn').addEventListener('click', () => {{
      seatSelects.forEach((select) => {{ select.value = RANDOM_AGENT_ID; }});
    }});
    selfplayModeBtn.addEventListener('click', () => setMode('selfplay'));
    humanModeBtn.addEventListener('click', () => setMode('human'));
    humanSeatSelect.addEventListener('change', refreshModeControls);
    gameModeSelect.addEventListener('change', refreshModeControls);
    runBtn.addEventListener('click', () => {{
      if (activeMode === 'human') {{
        startInteractiveMatch();
      }} else {{
        runSimulation();
      }}
    }});

    buildGameModeControl();
    buildHumanSeatControl();
    buildSeatControls();
    setRandomSeed({{ announce: false }});
  </script>
</body>
</html>"""

    def render_viewer_document(self, viewer_html: str) -> str:
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>麻将回放视图</title>
  <style>
    html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #0b0d11; }}
    body {{ color: #e7ecf2; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
  </style>
</head>
<body>
{viewer_html}
<script>
(function() {{
  let pendingAppendEvents = [];
  let pendingAppendTimer = null;

  function applyAppend(events) {{
    const viewer = window.__mahjongViewer;
    if (!viewer || !viewer.gameState || !Array.isArray(events)) {{
      return false;
    }}
    events.forEach((event) => viewer.gameState.appendEvent(event));
    if (typeof viewer.updateImmediate === 'function') {{
      viewer.updateImmediate();
    }} else if (typeof viewer.update === 'function') {{
      viewer.update();
    }}
    return true;
  }}

  function queueAppend(events) {{
    pendingAppendEvents = pendingAppendEvents.concat(events);
    if (pendingAppendTimer) {{
      return;
    }}
    let attempts = 0;
    const retry = () => {{
      pendingAppendTimer = null;
      if (pendingAppendEvents.length === 0) {{
        return;
      }}
      if (applyAppend(pendingAppendEvents)) {{
        pendingAppendEvents = [];
        return;
      }}
      attempts += 1;
      if (attempts < 40) {{
        pendingAppendTimer = window.setTimeout(retry, 50);
      }}
    }};
    pendingAppendTimer = window.setTimeout(retry, 50);
  }}

  window.addEventListener('message', (event) => {{
    const message = event.data;
    if (!message || message.type !== 'mahjong-viewer-append') {{
      return;
    }}
    const events = Array.isArray(message.events) ? message.events : [];
    if (!applyAppend(events)) {{
      queueAppend(events);
    }}
  }});
}})();
</script>
</body>
</html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Mahjong self-play web GUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    repo_root = Path(__file__).resolve().parents[1]
    app = MahjongGUIApp(repo_root=repo_root)
    server = MahjongGUIHTTPServer((args.host, args.port), MahjongGUIHandler, app)
    print(f"Mahjong self-play GUI listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
