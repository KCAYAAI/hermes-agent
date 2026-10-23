"""KC r39 review: a Telegram image batch whose every photo and GIF went out as its link (#160210:
not delivered media) lost nothing, so it carries ``link_fallback=True`` and KC's progress-card rule
(``last_delivery_complete``) does not read it as a loss. One link never hides another item's loss."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from plugins.platforms.telegram.adapter import TelegramAdapter

LINK = SendResult(success=True, message_id="link", link_fallback=True)
LOST = SendResult(success=False, error="upload failed")


@pytest.fixture
def adapter(monkeypatch):
    from telegram.error import BadRequest

    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    monkeypatch.setattr("tools.url_safety.is_safe_url", lambda _url: True)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="123456:test-token", extra={}))
    adapter._bot = MagicMock()
    adapter._bot.send_media_group = AsyncMock(side_effect=BadRequest("wrong type of the web page content"))
    adapter._compress_image_to_jpeg = lambda _path: None
    monkeypatch.setattr(BasePlatformAdapter, "send_image_file", AsyncMock(return_value=LOST))
    return adapter


def _per_item(adapter, monkeypatch, photo, gif=LINK):
    monkeypatch.setattr(adapter, "send_image", AsyncMock(
        side_effect=lambda **kw: LOST if "bad" in kw["image_url"] else photo))
    monkeypatch.setattr(adapter, "send_animation", AsyncMock(
        side_effect=lambda **kw: LOST if "bad" in kw["animation_url"] else gif))


@pytest.mark.asyncio
@pytest.mark.parametrize("images", [
    [("https://example.com/a.png", ""), ("https://example.com/b.png", "")],
    [("https://example.com/a.gif", "")],
    [("https://example.com/a.gif", ""), ("https://example.com/b.png", "")],
], ids=["photos", "gif", "gif-and-photo"])
async def test_every_item_sent_as_its_link_is_link_only(adapter, monkeypatch, images):
    _per_item(adapter, monkeypatch, LINK)
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False and result.link_fallback is True


@pytest.mark.asyncio
@pytest.mark.parametrize("images", [
    [("https://example.com/a.png", ""), ("https://example.com/bad.png", "")],
    [("https://example.com/bad.gif", ""), ("https://example.com/b.png", "")],
    [("https://example.com/a.gif", ""), ("https://example.com/bad.gif", "")],
], ids=["photo-lost", "gif-lost-beside-a-linked-photo", "gif-lost-beside-a-linked-gif"])
async def test_a_link_never_hides_another_items_loss(adapter, monkeypatch, images):
    _per_item(adapter, monkeypatch, LINK)
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False and result.link_fallback is False


@pytest.mark.asyncio
async def test_a_delivered_photo_is_not_link_only(adapter, monkeypatch):
    _per_item(adapter, monkeypatch, SendResult(success=True, message_id="photo"))
    result = await adapter.send_multiple_images("123", [("https://example.com/a.png", "")])
    assert result.success is True and result.link_fallback is False
