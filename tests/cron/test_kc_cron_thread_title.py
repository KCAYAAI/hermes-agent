"""KC carry: a continuable cron job's Slack thread is titled with the job name only.

Nathan (2026-12-17): thread titles read "🤖 <job name>". The bot that posts already shows who
opened it, so core must not add a "Hermes — " prefix. The emoji and bold come from each profile's
locale overlay (``<home>/locales/en.yaml`` key ``platform.slack.handoff.seed``), not from core.
"""
import asyncio
import threading

from cron.scheduler_delivery import _open_continuable_cron_thread


class _Adapter:
    name = "slack"

    def __init__(self):
        self.names = []

    async def create_handoff_thread(self, chat_id, name):
        self.names.append(name)
        return "1797476982.846759"


def test_cron_thread_title_is_job_name_only():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        adapter = _Adapter()
        job = {"id": "2c0bd9c2dff7", "name": "Social engagement check | daily 6 PM (30-day test)"}
        assert _open_continuable_cron_thread(job, adapter, "C0BL0BCRLD9", loop) == "1797476982.846759"
        assert adapter.names == ["Social engagement check | daily 6 PM (30-day test)"]
        assert "Hermes" not in adapter.names[0]
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
