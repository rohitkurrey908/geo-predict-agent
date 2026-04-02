"""
GeoPredict Agent — Flet desktop + web (Replit compatible).
Layout: left predictions | center chat | right alerts + media + X post.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root on path (VS Code / Cursor / Replit)
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import flet as ft

import config
from agent.graph import run_chat_turn, run_pipeline
from agent.memory import get_memory
from agent.nodes import visualizer_alert_node
from nn_model.model import train_quick
from utils.helpers import post_to_x
from utils.scheduler import ContinuousScheduler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("geopredict")

# --- Theme (dark modern) ---
BG = "#0b1020"
PANEL = "#121a2e"
CARD = "#1a2438"
ACCENT = "#58a6ff"
TEXT = "#e6edf3"
MUTED = "#8b949e"
DANGER = "#f85149"

# Flet 0.84+ requires Image.src; use a 1×1 transparent PNG until a forecast image exists.
_PLACEHOLDER_IMAGE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


async def main(page: ft.Page) -> None:
    page.title = "GeoPredict Agent"
    page.theme_mode = ft.ThemeMode.DARK
    page.theme = ft.Theme(
        color_scheme_seed=ACCENT,
        visual_density=ft.VisualDensity.COMFORTABLE,
    )
    page.bgcolor = BG
    page.padding = 0
    page.window.width = 1280
    page.window.height = 800

    loop = asyncio.get_running_loop()
    mem = get_memory()
    sched = ContinuousScheduler()
    last_state: dict = {}
    loading = ft.Ref[ft.ProgressRing]()
    pred_list = ft.Ref[ft.Column]()
    chat_col = ft.Ref[ft.Column]()
    alerts_col = ft.Ref[ft.Column]()
    img_ref = ft.Ref[ft.Image]()
    video_slot = ft.Ref[ft.Column]()
    chat_input = ft.Ref[ft.TextField]()
    auto_x = ft.Ref[ft.Switch]()

    def refresh_predictions() -> None:
        assert pred_list.current is not None
        pred_list.current.controls.clear()
        rows = mem.recent_predictions(40)
        for r in rows:
            prob = float(r.get("probability") or 0)
            ctx = (r.get("summary") or "").replace("\n", " ").strip()[:160]
            card = ft.Container(
                content=ft.Column(
                    [
                        ft.Text(
                            str(r.get("event_name") or "Event"),
                            size=13,
                            weight=ft.FontWeight.W_600,
                            color=TEXT,
                        ),
                        ft.Text(f"{prob:.1f}% • target {str(r.get('forecast_date') or '')[:16]}", color=ACCENT, size=12),
                        ft.Text(
                            f"saved {str(r.get('created_at') or '')[:16]}",
                            size=11,
                            color=MUTED,
                        ),
                        ft.Text(ctx, size=10, color=MUTED) if ctx else ft.Container(height=0),
                    ],
                    spacing=2,
                    tight=True,
                ),
                padding=10,
                bgcolor=CARD,
                border_radius=8,
                margin=ft.Margin.only(bottom=8),
            )
            pred_list.current.controls.append(card)
        pred_list.current.update()

    def render_alerts(state: dict) -> None:
        assert alerts_col.current is not None
        alerts_col.current.controls.clear()
        for a in state.get("alerts") or []:
            alerts_col.current.controls.append(
                ft.Container(
                    content=ft.Text(str(a), color=DANGER, size=13),
                    padding=8,
                    bgcolor="#2d1b1b",
                    border_radius=6,
                    margin=ft.Margin.only(bottom=6),
                )
            )
        alerts_col.current.update()

    def render_media(state: dict) -> None:
        iu, vu = state.get("image_url"), state.get("video_url")
        if img_ref.current:
            if iu:
                img_ref.current.src = str(iu)
                img_ref.current.visible = True
            else:
                img_ref.current.src = _PLACEHOLDER_IMAGE
                img_ref.current.visible = False
            img_ref.current.update()
        if video_slot.current is not None:
            video_slot.current.controls.clear()
            if vu:
                try:
                    vm = getattr(ft, "VideoMedia", None)
                    if vm is not None:
                        video_slot.current.controls.append(
                            ft.Video(
                                height=220,
                                border_radius=8,
                                playlist=[vm(vu)],
                            )
                        )
                    else:
                        raise RuntimeError("VideoMedia unavailable")
                except Exception:
                    video_slot.current.controls.append(
                        ft.Text(f"Video URL (open in browser): {vu}", color=ACCENT, selectable=True)
                    )
            video_slot.current.update()

    def append_chat(role: str, text: str) -> None:
        assert chat_col.current is not None
        is_user = role == "user"
        bubble = ft.Container(
            content=ft.Text(text, color=TEXT, selectable=True),
            padding=12,
            bgcolor="#1f6feb" if is_user else PANEL,
            border_radius=12,
            margin=ft.Margin.only(
                left=40 if is_user else 0,
                right=0 if is_user else 40,
                bottom=8,
            ),
            alignment=ft.Alignment.CENTER_RIGHT if is_user else ft.Alignment.CENTER_LEFT,
        )
        chat_col.current.controls.append(bubble)
        chat_col.current.update()

    async def set_loading(v: bool) -> None:
        if loading.current:
            loading.current.visible = v
            loading.current.update()
        page.update()

    async def run_full_pipeline(mode: str = "manual") -> None:
        nonlocal last_state
        await set_loading(True)
        try:
            state = await asyncio.to_thread(
                run_pipeline,
                {"pipeline_mode": mode, "errors": [], "user_query": ""},
            )
            last_state = dict(state)
            refresh_predictions()
            render_alerts(state)
            render_media(state)
            if auto_x.current and auto_x.current.value:
                txt = _tweet_text(state)
                ok, msg = await asyncio.to_thread(post_to_x, txt, state.get("image_url"))
                append_chat("assistant", f"[Auto X] {'OK' if ok else msg}")
            append_chat("assistant", _format_assistant(state))
            mem.add_chat("assistant", _format_assistant(state))
        except Exception as ex:
            logger.exception("pipeline: %s", ex)
            append_chat("assistant", f"Error: {ex}")
        finally:
            await set_loading(False)

    def _tweet_text(state: dict) -> str:
        preds = state.get("predictions") or []
        top = preds[0] if preds else {}
        name = top.get("event_name", "Geo scenario")
        prob = top.get("probability_percent", 0)
        return f"GeoPredict: {name} (~{prob}%). #geopolitics #AI"

    def _format_assistant(state: dict) -> str:
        parts = []
        oh = (state.get("outlook_headline") or "").strip()
        if oh:
            parts.append(f"🎯 Outlook ({config.FORECAST_HORIZON_DAYS}d window):\n{oh}")
        if state.get("analyst_notes"):
            parts.append("📌 Analyst:\n" + str(state["analyst_notes"])[:3500])
        preds = state.get("predictions") or []
        if preds:
            lines = []
            for p in preds:
                base = f"- {p.get('event_name')}: {p.get('probability_percent')}% by {p.get('forecast_date')}"
                why = (p.get("rationale") or "").strip()
                if why:
                    lines.append(base + f"\n  → {why[:500]}")
                else:
                    lines.append(base)
            parts.append(
                f"🔮 Future scenarios (next {config.FORECAST_HORIZON_DAYS} days, model-generated):\n"
                + "\n".join(lines)
            )
        if state.get("preparation_steps"):
            parts.append("🛡️ Prep:\n" + "\n".join(f"- {s}" for s in state["preparation_steps"][:8]))
        if state.get("reflection"):
            parts.append("🪞 Reflection:\n" + str(state["reflection"])[:2000])
        errs = state.get("errors") or []
        if errs:
            parts.append("⚠️ Notes:\n" + "\n".join(errs))
        return "\n\n".join(parts) if parts else "(no output)"

    async def on_train(_: ft.ControlEvent) -> None:
        await set_loading(True)
        try:
            _, loss = await asyncio.to_thread(train_quick)
            append_chat("assistant", f"NN trained. Final loss ≈ {loss:.6f}. Weights saved.")
        except Exception as ex:
            append_chat("assistant", f"Train failed: {ex}")
        finally:
            await set_loading(False)

    async def on_gen_visuals(_: ft.ControlEvent) -> None:
        nonlocal last_state
        if not last_state:
            append_chat("assistant", "Run a prediction first — no state for visuals.")
            return
        await set_loading(True)
        try:
            out = await asyncio.to_thread(visualizer_alert_node, dict(last_state))
            merged = {**last_state, **out}
            last_state = merged
            render_alerts(merged)
            render_media(merged)
            append_chat("assistant", "Visuals regenerated (Grok Imagine via fal.ai).")
        except Exception as ex:
            append_chat("assistant", f"Visual gen failed: {ex}")
        finally:
            await set_loading(False)

    async def on_post_x(_: ft.ControlEvent) -> None:
        if not last_state:
            append_chat("assistant", "Nothing to post yet.")
            return
        txt = _tweet_text(last_state)
        ok, msg = await asyncio.to_thread(post_to_x, txt, last_state.get("image_url"))
        append_chat("assistant", f"X: {'Posted.' if ok else msg}")

    async def on_send_chat(_: ft.ControlEvent) -> None:
        nonlocal last_state
        assert chat_input.current is not None
        t = (chat_input.current.value or "").strip()
        if not t:
            return
        chat_input.current.value = ""
        append_chat("user", t)
        mem.add_chat("user", t)
        await set_loading(True)
        try:
            state = await asyncio.to_thread(run_chat_turn, t)
            last_state = dict(state)
            refresh_predictions()
            render_alerts(state)
            render_media(state)
            append_chat("assistant", _format_assistant(state))
            mem.add_chat("assistant", _format_assistant(state))
        except Exception as ex:
            append_chat("assistant", f"Chat error: {ex}")
        finally:
            await set_loading(False)

    async def on_run_forecast(_: ft.ControlEvent) -> None:
        await run_full_pipeline("manual")

    cont_mode = ft.Switch(label="Start Continuous Mode", active_color=ACCENT)

    async def on_cont_change(_: ft.ControlEvent) -> None:
        if cont_mode.value:

            def job() -> None:
                fut = asyncio.run_coroutine_threadsafe(run_full_pipeline("continuous"), loop)
                try:
                    fut.result(timeout=900)
                except Exception:
                    logger.exception("continuous job failed")

            await run_full_pipeline("continuous")
            sched.start(job, hours=2)
            append_chat("assistant", "Continuous mode ON — every 2 hours + first run already executed.")
        else:
            sched.stop()
            append_chat("assistant", "Continuous mode OFF.")

    cont_mode.on_change = on_cont_change

    top = ft.Container(
        content=ft.Row(
            [
                ft.Text("GeoPredict Agent", size=20, weight=ft.FontWeight.BOLD, color=TEXT),
                ft.Container(expand=True),
                ft.FilledButton(
                    "Run forecast",
                    icon=ft.Icons.TRENDING_UP,
                    on_click=on_run_forecast,
                    style=ft.ButtonStyle(bgcolor="#238636", color=TEXT),
                ),
                cont_mode,
                ft.Switch(ref=auto_x, label="Auto-post X", active_color=ACCENT),
                ft.FilledButton("Train NN", icon=ft.Icons.MODEL_TRAINING, on_click=on_train),
                ft.FilledButton("Generate Visuals", icon=ft.Icons.MOVIE_CREATION, on_click=on_gen_visuals),
                ft.ProgressRing(ref=loading, width=22, height=22, stroke_width=2, visible=False),
            ],
            alignment=ft.MainAxisAlignment.START,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        padding=ft.Padding.symmetric(horizontal=16, vertical=12),
        bgcolor=PANEL,
    )

    left = ft.Container(
        content=ft.Column(
            [
                ft.Text("Live Predictions", size=16, weight=ft.FontWeight.W_600, color=TEXT),
                ft.Container(
                    content=ft.Column(ref=pred_list, scroll=ft.ScrollMode.AUTO, expand=True),
                    expand=True,
                ),
            ],
            expand=True,
        ),
        width=300,
        padding=12,
        bgcolor=PANEL,
    )

    center = ft.Container(
        content=ft.Column(
            [
                ft.Text("Chat", size=16, weight=ft.FontWeight.W_600, color=TEXT),
                ft.Container(
                    content=ft.Column(ref=chat_col, scroll=ft.ScrollMode.AUTO, expand=True),
                    expand=True,
                    border=ft.Border.all(width=1, color="#30363d"),
                    border_radius=10,
                    padding=8,
                ),
                ft.Row(
                    [
                        ft.TextField(
                            ref=chat_input,
                            hint_text="Ask anything — geopolitics, scenarios, prep steps…",
                            expand=True,
                            multiline=True,
                            min_lines=1,
                            max_lines=4,
                            bgcolor=CARD,
                            color=TEXT,
                            border_radius=10,
                            on_submit=on_send_chat,
                        ),
                        ft.IconButton(icon=ft.Icons.SEND, icon_color=ACCENT, on_click=on_send_chat, tooltip="Send"),
                    ],
                    spacing=8,
                ),
            ],
            expand=True,
            spacing=8,
        ),
        expand=True,
        padding=12,
    )

    right = ft.Container(
        content=ft.Column(
            [
                ft.Text("High-risk Alerts", size=16, weight=ft.FontWeight.W_600, color=DANGER),
                ft.Column(ref=alerts_col, spacing=6, scroll=ft.ScrollMode.AUTO),
                ft.Divider(color="#30363d"),
                ft.Text("Generated PHOTO", size=14, weight=ft.FontWeight.W_500, color=TEXT),
                ft.Image(
                    src=_PLACEHOLDER_IMAGE,
                    ref=img_ref,
                    visible=False,
                    border_radius=8,
                    fit=ft.BoxFit.CONTAIN,
                    height=220,
                    gapless_playback=True,
                ),
                ft.Text("Generated VIDEO", size=14, weight=ft.FontWeight.W_500, color=TEXT),
                ft.Column(ref=video_slot, spacing=6),
                ft.FilledButton(
                    "Post to X",
                    icon=ft.Icons.SHARE,
                    on_click=on_post_x,
                    style=ft.ButtonStyle(bgcolor=ACCENT, color=BG),
                ),
            ],
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        ),
        width=380,
        padding=12,
        bgcolor=PANEL,
    )

    body = ft.Row([left, center, right], expand=True, spacing=0)

    page.add(
        ft.Column(
            [top, ft.Divider(height=1, color="#30363d"), body],
            expand=True,
            spacing=0,
        )
    )

    refresh_predictions()
    append_chat("assistant", "Welcome — configure .env keys, then run Continuous Mode or chat.")


if __name__ == "__main__":
    _ROOT.joinpath("assets").mkdir(parents=True, exist_ok=True)
    ft.run(main)
