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


@pytest.mark.asyncio
async def test_a_gif_whose_send_raises_beside_a_linked_gif_is_not_link_only(adapter, monkeypatch):
    """r39 pass 4b review (Fable nit): the raise path of ``send_animations`` marks the GIF lost."""
    _per_item(adapter, monkeypatch, LINK)

    async def animation(**kw):
        if "bad" in kw["animation_url"]:
            raise RuntimeError("socket closed")
        return LINK

    monkeypatch.setattr(adapter, "send_animation", AsyncMock(side_effect=animation))
    result = await adapter.send_multiple_images(
        "123", [("https://example.com/bad.gif", ""), ("https://example.com/a.gif", "")])
    assert result.success is False and result.link_fallback is False


PHOTO = SendResult(success=True, message_id="photo")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes, footer_landed", [
    ([PHOTO, LINK, LOST], False),  # the footer's B was lost; the other B went out as its link
    ([PHOTO, LOST, LINK], True),   # the footer's B went out as its link; the other B was lost
    ([PHOTO, LOST, PHOTO], True),
    ([PHOTO, PHOTO, LOST], False),
], ids=["footer-copy-lost", "footer-copy-linked", "footer-copy-uploaded", "footer-copy-lost-other-uploaded"])
async def test_the_footer_photo_is_judged_by_its_own_send_not_by_its_url(adapter, monkeypatch, outcomes, footer_landed):
    """r39 pass 4b review (Astra blocker): a photo URL repeated in one reply (A, B, B; the footer rides
    on the last B). Whether the footer landed follows that occurrence's own send, not the first
    matching URL in ``linked`` or ``failed``, so a lost footer is sent on its own (and a failed
    standalone footer keeps the progress bubble) and a landed one is never sent twice."""
    from gateway.runtime_footer import caption_landed, caption_with_footer, send_footer_unless_captioned

    monkeypatch.setattr(adapter, "send_image", AsyncMock(side_effect=list(outcomes)))
    images, attached = caption_with_footer(adapter, [
        ("https://example.com/a.png", ""), ("https://example.com/b.png", ""), ("https://example.com/b.png", "")],
        "model · 5%")
    assert attached and getattr(images[2][1], "runtime_footer", "")
    result = await adapter.send_multiple_images("123", images)
    assert result.success is True
    assert caption_landed(result, images) is footer_landed
    recorded = []
    monkeypatch.setattr(adapter, "_send_with_retry", AsyncMock(return_value=SendResult(success=False, error="flood")))
    await send_footer_unless_captioned(adapter, "123", images, result, None, recorded.append)
    assert [r.success for r in recorded] == ([] if footer_landed else [False])
