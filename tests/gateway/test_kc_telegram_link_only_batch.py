"""KC r39 review: a Telegram image batch whose every photo and GIF went out as its link (#160210:
not delivered media) lost nothing, so it carries ``link_fallback=True`` with no ``error_kind`` and KC's
progress-card rule (``last_delivery_complete``) does not read it as a loss. One link never hides another
item's loss: since r51 a batch with a link and a lost item also carries upstream's ``link_fallback``
(a link reached the chat, so no "couldn't deliver" notice) and KC marks the loss ``error_kind="partial"``."""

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
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)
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
    assert result.success is False and result.link_fallback is True and result.error_kind == "partial"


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
    assert result.success is False and result.link_fallback is True and result.error_kind == "partial"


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
    # r39 pass 6b review (Astra blocker 2): one B was definitely lost, so the delivered batch is
    # incomplete whether or not the footer's own B landed, and KC keeps the progress bubble.
    assert result.error_kind == "partial"
    assert caption_landed(result, images) is footer_landed
    recorded = []
    monkeypatch.setattr(adapter, "_send_with_retry", AsyncMock(return_value=SendResult(success=False, error="flood")))
    await send_footer_unless_captioned(adapter, "123", images, result, None, recorded.append)
    assert [r.success for r in recorded] == ([] if footer_landed else [False])


DEFERRED = SendResult(success=False, error="flood control", raw_response={"deferred_upload": True})
CAPTION_SENT = SendResult(success=False, error="image failed", raw_response={"caption_sent": True})


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes, link_only, error_kind", [
    ([LINK, DEFERRED], True, None),            # A went out as its link, B is queued for its re-upload: as live
    ([DEFERRED], False, None),                 # a lone deferred photo is not a link fallback
    ([LINK, DEFERRED, LOST], True, "partial"),  # a definite loss beside them still counts
], ids=["linked-and-deferred", "lone-deferred", "linked-deferred-and-lost"])
async def test_a_flood_deferred_photo_is_not_a_loss_beside_a_link(adapter, monkeypatch, outcomes, link_only, error_kind):
    """r39 pass 6b review (Astra blocker 4, Fable finding 1): a flood-deferred photo sits in ``failed``
    and ``deferred`` alike; only the photos outside ``deferred`` are lost, so a batch of links plus a
    queued re-upload reads as link-only, as live read it (live deletes the bubble after the window)."""
    monkeypatch.setattr(adapter, "send_image", AsyncMock(side_effect=list(outcomes)))
    images = [(f"https://example.com/{n}.png", "") for n in "abc"[:len(outcomes)]]
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False and result.link_fallback is link_only
    assert result.error_kind == error_kind


@pytest.mark.asyncio
async def test_a_footer_whose_caption_went_out_as_text_is_not_sent_again(adapter, monkeypatch):
    """r39 pass 6b review (Astra blocker 3): two spellings of one photo, the first flood-deferred, the
    footer-carrying one refused as photo and document while its caption-only text send succeeded
    (``emit_media_warning`` with warnings hidden). The footer is in the chat: no standalone copy."""
    from gateway.runtime_footer import caption_landed, caption_with_footer, send_footer_unless_captioned

    monkeypatch.setattr(adapter, "send_image", AsyncMock(side_effect=[DEFERRED, CAPTION_SENT]))
    images, attached = caption_with_footer(adapter, [
        ("https://example.com/b.png", ""), ("https://example.com/./b.png", "")], "model · 5%")
    assert attached and getattr(images[1][1], "runtime_footer", "")
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False
    assert caption_landed(result, images) is True
    recorded = []
    monkeypatch.setattr(adapter, "_send_with_retry", AsyncMock(return_value=SendResult(success=True)))
    await send_footer_unless_captioned(adapter, "123", images, result, None, recorded.append)
    assert recorded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("caption_ok", [True, False], ids=["caption-sent", "caption-refused"])
async def test_hidden_media_warning_reports_a_caption_that_went_out(adapter, monkeypatch, caption_ok):
    """The hidden ``emit_media_warning`` path still reports the media failure, and says whether the
    caption itself reached the chat (``raw_response["caption_sent"]``) without marking media sent."""
    monkeypatch.setattr(adapter, "warning_notifications_enabled", lambda *a, **k: False)
    sent = SendResult(success=caption_ok, error=None if caption_ok else "flood")
    monkeypatch.setattr(adapter, "send", AsyncMock(return_value=sent))
    result = await adapter.emit_media_warning("123", "image failed", caption="cap\nmodel · 5%")
    assert result.success is False and result.error == "image failed"
    assert result.raw_response == ({"caption_sent": True} if caption_ok else None)
    adapter.send.assert_awaited_once()


DEFERRED_GIF = SendResult(success=False, error="flood control", raw_response={"deferred_upload": True})
GIF = SendResult(success=True, message_id="gif")


def _gifs_then_photos(adapter, monkeypatch, gif_outcomes, photo_outcomes=()):
    monkeypatch.setattr(adapter, "send_animation", AsyncMock(side_effect=list(gif_outcomes)))
    monkeypatch.setattr(adapter, "send_image", AsyncMock(side_effect=list(photo_outcomes)))
    return ([(f"https://example.com/g{i}.gif", "") for i in range(len(gif_outcomes))]
            + [(f"https://example.com/p{i}.png", "") for i in range(len(photo_outcomes))])


@pytest.mark.asyncio
@pytest.mark.parametrize("gifs, link_only, error_kind", [
    ([LINK, DEFERRED_GIF], True, None),   # A's link posted, B queued for its re-upload: as live
    ([DEFERRED_GIF], False, None),        # a lone queued GIF stays incomplete (not delivered, no link)
    ([LINK, DEFERRED_GIF, LOST], True, "partial"),
], ids=["gif-linked-and-queued", "lone-queued-gif", "gif-linked-queued-and-lost"])
async def test_a_flood_queued_gif_is_not_a_loss(adapter, monkeypatch, gifs, link_only, error_kind):
    """r39 pass 7 review (Astra blocker 1, Fable finding 1): a GIF flood control only queued for its
    re-upload (``deferred_upload``) is not lost, as a queued photo is not."""
    images = _gifs_then_photos(adapter, monkeypatch, gifs)
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False and result.link_fallback is link_only
    assert result.error_kind == error_kind


@pytest.mark.asyncio
async def test_a_queued_gif_and_a_queued_photo_beside_a_delivered_gif_are_not_partial(adapter, monkeypatch):
    """r39 pass 7 review (Fable finding 1, input A): GIF 1 uploads, GIF 2 and the photo are queued;
    nothing was lost, so the batch is complete (live deletes the bubble after the window)."""
    images = _gifs_then_photos(adapter, monkeypatch, [GIF, DEFERRED_GIF], [DEFERRED])
    result = await adapter.send_multiple_images("123", images)
    assert result.success is True and result.error_kind is None


CAPTION_UNCERTAIN = SendResult(success=False, error="image failed", raw_response={"caption_uncertain": True})


@pytest.mark.asyncio
async def test_a_footer_whose_caption_may_be_in_the_chat_is_not_sent_again(adapter, monkeypatch):
    """r39 pass 7 review (Astra blocker 2): the footer copy's caption-only text send lost its receipt
    (``delivery_uncertain``); it may be in the chat, so no standalone footer; the photo is still lost."""
    from gateway.runtime_footer import caption_landed, caption_with_footer, send_footer_unless_captioned

    monkeypatch.setattr(adapter, "send_image", AsyncMock(side_effect=[DEFERRED, CAPTION_UNCERTAIN]))
    images, attached = caption_with_footer(adapter, [
        ("https://example.com/b.png", ""), ("https://example.com/./b.png", "")], "model · 5%")
    assert attached
    result = await adapter.send_multiple_images("123", images)
    assert result.success is False and result.link_fallback is False
    assert caption_landed(result, images) is True
    recorded = []
    monkeypatch.setattr(adapter, "_send_with_retry", AsyncMock(return_value=SendResult(success=True)))
    await send_footer_unless_captioned(adapter, "123", images, result, None, recorded.append)
    assert recorded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sent, raw", [
    (SendResult(success=False, error="timed out", raw_response={"delivery_uncertain": True}), {"caption_uncertain": True}),
    (SendResult(success=False, error="bad request"), None),
], ids=["caption-receipt-lost", "caption-refused"])
async def test_hidden_media_warning_keeps_an_uncertain_caption_apart(adapter, monkeypatch, sent, raw):
    """An uncertain caption receipt is reported as ``caption_uncertain``, never as the media's own
    ``delivery_uncertain``; a definite refusal reports nothing."""
    monkeypatch.setattr(adapter, "warning_notifications_enabled", lambda *a, **k: False)
    monkeypatch.setattr(adapter, "send", AsyncMock(return_value=sent))
    result = await adapter.emit_media_warning("123", "image failed", caption="cap")
    assert result.success is False and result.raw_response == raw
