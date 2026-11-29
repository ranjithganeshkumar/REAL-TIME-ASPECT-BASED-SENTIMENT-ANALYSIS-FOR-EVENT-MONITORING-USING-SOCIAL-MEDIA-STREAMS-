"""YouTube Data API v3: video lookup, comment threads, and live chat."""
from __future__ import annotations

import re

import requests

BASE = "https://www.googleapis.com/youtube/v3"


class YouTubeError(Exception):
    pass


def extract_video_id(value: str) -> str:
    text = (value or "").strip()
    if re.fullmatch(r"[\w-]{11}", text):
        return text
    match = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([\w-]{11})", text)
    if not match:
        raise YouTubeError("Could not find a video ID in that URL.")
    return match.group(1)


def _get(path: str, params: dict, timeout: int = 25) -> dict:
    try:
        response = requests.get(f"{BASE}/{path}", params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise YouTubeError(f"Network error talking to YouTube: {exc}") from exc
    if response.status_code == 200:
        return response.json()
    reason, message = "", response.text[:200]
    try:
        err = response.json()["error"]
        reason = (err.get("errors") or [{}])[0].get("reason", "")
        message = err.get("message", "")
    except Exception:
        pass
    if "API key not valid" in message:
        reason = "keyInvalid"
    friendly = {
        "commentsDisabled": "Comments are disabled on this video.",
        "videoNotFound": "Video not found. It may be private, deleted, or the ID is wrong.",
        "liveChatNotFound": "No live chat is attached to this video.",
        "liveChatEnded": "Live chat has ended for this stream.",
        "liveChatDisabled": "Live chat is turned off for this stream.",
        "quotaExceeded": "YouTube API daily quota is used up. Try again tomorrow or use another key.",
        "keyInvalid": "The YouTube API key is invalid.",
        "forbidden": "YouTube refused this request. Comments or chat may be restricted.",
        "accessNotConfigured": "Enable YouTube Data API v3 on the Google Cloud project for this key.",
        "ipRefererBlocked": "This API key has IP or referrer restrictions that block this machine.",
    }
    raise YouTubeError(friendly.get(reason, f"YouTube API error ({response.status_code}): {message}"))


def _kind(snippet: dict, live: dict) -> str:
    broadcast = snippet.get("liveBroadcastContent", "none")
    if broadcast == "live" or (live.get("actualStartTime") and not live.get("actualEndTime")):
        return "live"
    if broadcast == "upcoming":
        return "upcoming"
    if live.get("actualStartTime") or live.get("actualEndTime"):
        return "replay"
    return "video"


def get_video(key: str, video_id: str) -> dict:
    data = _get(
        "videos",
        {"part": "snippet,statistics,liveStreamingDetails", "id": video_id, "key": key},
    )
    if not data.get("items"):
        raise YouTubeError("Video not found. It may be private, deleted, or the ID is wrong.")
    item = data["items"][0]
    snippet = item["snippet"]
    stats = item.get("statistics") or {}
    live = item.get("liveStreamingDetails") or {}
    viewers = live.get("concurrentViewers")
    thumbs = snippet.get("thumbnails") or {}
    thumb = (thumbs.get("medium") or thumbs.get("default") or {}).get("url")
    return {
        "id": video_id,
        "title": snippet.get("title", ""),
        "channel": snippet.get("channelTitle", ""),
        "published": snippet.get("publishedAt", ""),
        "views": int(stats.get("viewCount", 0)),
        "likes": int(stats.get("likeCount", 0)),
        "comment_count": int(stats.get("commentCount", 0)),
        "thumbnail": thumb,
        "kind": _kind(snippet, live),
        "live_chat_id": live.get("activeLiveChatId"),
        "concurrent_viewers": int(viewers) if viewers is not None else None,
        "actual_start": live.get("actualStartTime"),
        "actual_end": live.get("actualEndTime"),
        "scheduled_start": live.get("scheduledStartTime"),
    }


def _comment_row(comment_id, snippet, is_reply=False, reply_count=0, source="comment"):
    return {
        "comment_id": comment_id,
        "author": snippet.get("authorDisplayName", ""),
        "text": snippet.get("textDisplay", ""),
        "likes": int(snippet.get("likeCount", 0)),
        "published": snippet.get("publishedAt"),
        "is_reply": is_reply,
        "reply_count": reply_count,
        "source": source,
    }


def fetch_comments(key, video_id, max_comments=200, order="relevance", include_replies=False) -> list[dict]:
    """Top-level comments, plus the replies YouTube inlines on each thread when requested."""
    rows, token = [], None
    while len(rows) < max_comments:
        params = {
            "part": "snippet,replies" if include_replies else "snippet",
            "videoId": video_id,
            "maxResults": min(100, max_comments),
            "order": order,
            "textFormat": "plainText",
            "key": key,
        }
        if token:
            params["pageToken"] = token
        data = _get("commentThreads", params)
        for thread in data.get("items", []):
            top = thread["snippet"]["topLevelComment"]
            rows.append(
                _comment_row(
                    top["id"],
                    top["snippet"],
                    reply_count=thread["snippet"].get("totalReplyCount", 0),
                )
            )
            if include_replies:
                for reply in (thread.get("replies") or {}).get("comments", []):
                    rows.append(_comment_row(reply["id"], reply["snippet"], is_reply=True))
            if len(rows) >= max_comments:
                break
        token = data.get("nextPageToken")
        if not token:
            break
    return rows[:max_comments]


def _chat_text(snippet: dict) -> str:
    text = snippet.get("displayMessage") or ""
    if text.strip():
        return text
    superchat = snippet.get("superChatDetails") or {}
    return superchat.get("userComment") or ""


def fetch_live_chat(key, chat_id, max_messages=200, page_token=None):
    """One page of live chat.

    The first call (no page token) returns the recent window, newest last.
    Later calls must wait about `poll_ms` and pass the returned page token;
    those calls contain only messages that arrived after the previous page.
    """
    params = {
        "part": "snippet,authorDetails",
        "liveChatId": chat_id,
        "maxResults": max(200, min(2000, int(max_messages))),
        "key": key,
    }
    if page_token:
        params["pageToken"] = page_token
    data = _get("liveChat/messages", params, timeout=30)
    rows = []
    for item in data.get("items", []):
        snippet = item.get("snippet") or {}
        text = _chat_text(snippet)
        if not text.strip():
            continue
        author = (item.get("authorDetails") or {}).get("displayName", "")
        rows.append(
            {
                "comment_id": item.get("id"),
                "author": author,
                "text": text,
                "likes": 0,
                "published": snippet.get("publishedAt"),
                "is_reply": False,
                "reply_count": 0,
                "source": "live_chat",
            }
        )
    if len(rows) > max_messages:
        rows = rows[-max_messages:]
    poll_ms = int(data.get("pollingIntervalMillis") or 5000)
    return rows, data.get("nextPageToken"), poll_ms
