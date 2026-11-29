"""YouTube comment and live-chat sentiment dashboard.

Sentiment comes only from the AT-KAN-DGSR API (Backend/at_kan_dgsr_full.pt).

    streamlit run app.py
"""
import os
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import api_client as api
import aspects as asp
import youtube as yt

st.set_page_config(page_title="YouTube Sentiment", page_icon="📊", layout="wide")

COLORS = {"negative": "#c44536", "neutral": "#8d9096", "positive": "#2f7d4a"}
ORDER = ["negative", "neutral", "positive"]
KIND_LABEL = {"live": "Live", "replay": "Live replay", "upcoming": "Upcoming", "video": "Video"}


def _load_env():
    path = Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_env()


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(frame, **kwargs):
    try:
        st.dataframe(frame, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(frame, use_container_width=True, hide_index=True, **kwargs)


def fmt(value):
    number = int(value or 0)
    if number >= 1_000_000:
        return f"{number / 1e6:.1f}M"
    if number >= 10_000:
        return f"{number / 1e3:.1f}K"
    return f"{number:,}"


@st.cache_data(ttl=8, show_spinner=False)
def cached_health(base):
    return api.api_info(base)


def require_model(base):
    info = cached_health(base)
    if not info:
        raise RuntimeError(
            "The sentiment API is not running. From the Backend folder run: "
            "python -m uvicorn Main:app --host 127.0.0.1 --port 8000"
        )
    checkpoint = str(info.get("checkpoint", ""))
    model_name = str(info.get("model", ""))
    if checkpoint != "at_kan_dgsr_full.pt" and model_name != "AT-KAN-DGSR":
        raise RuntimeError(
            "This dashboard only scores text with your AT-KAN-DGSR model "
            "(at_kan_dgsr_full.pt). Point the API URL at that backend."
        )
    return info


def collect(key, url, source, max_items, order, replies):
    video = yt.get_video(key, yt.extract_video_id(url))
    kind = video["kind"]
    chat_id = video.get("live_chat_id")

    if source == "Auto":
        use_chat = kind == "live" and bool(chat_id)
        use_comments = not use_chat
    elif source == "Live chat":
        use_chat, use_comments = True, False
    elif source == "Comments":
        use_chat, use_comments = False, True
    else:
        use_chat, use_comments = True, True

    if kind == "upcoming" and use_chat and not chat_id:
        raise yt.YouTubeError("This stream has not started, so there is no live chat yet.")
    if use_chat and not chat_id:
        raise yt.YouTubeError(
            "No active live chat on this video. Choose Comments, or open the URL while the stream is live."
        )

    rows, note = [], ""
    page_token, poll_ms = None, None
    if use_comments:
        try:
            rows.extend(
                yt.fetch_comments(key, video["id"], max_items, order=order, include_replies=replies)
            )
        except yt.YouTubeError as exc:
            if not use_chat:
                raise
            note = str(exc)
    if use_chat:
        chat_rows, page_token, poll_ms = yt.fetch_live_chat(key, chat_id, max_messages=max_items)
        rows.extend(chat_rows)
    if not rows:
        detail = f" {note}" if note else ""
        raise RuntimeError("YouTube returned no comments or live-chat messages." + detail)
    return video, rows, {"chat_id": chat_id if use_chat else None, "page_token": page_token, "poll_ms": poll_ms, "note": note}


def prepare(raw, cfg):
    frame = pd.DataFrame(raw)
    frame["clean"] = frame["text"].map(asp.clean_text)
    frame["model_text"] = frame["clean"].map(asp.truncate)
    fetched = len(frame)
    keep = frame["model_text"].str.split().str.len() >= cfg["min_words"]
    if cfg["english_only"]:
        keep &= frame["model_text"].map(asp.is_english)
    frame = frame[keep].drop_duplicates("model_text").reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("Every message was filtered out. Lower the minimum word count or turn off English-only.")

    texts = frame["model_text"].tolist()
    auto = asp.extract_aspects(texts, cfg["max_aspects"], None)
    manual = [asp.match_manual(text, cfg["manual"]) for text in texts]
    combined = []
    for forced, found in zip(manual, auto):
        seen, chosen = set(), []
        for aspect in forced + found:
            if aspect.lower() not in seen:
                seen.add(aspect.lower())
                chosen.append(aspect)
        if not chosen:
            chosen = ["overall"]
        combined.append(chosen[: max(cfg["max_aspects"], len(forced))])
    frame["aspects"] = combined
    return frame, fetched


def score_frame(frame, cfg, on_progress=None):
    jobs = [
        {"comment_id": row.comment_id, "text": row.model_text, "aspects": list(row.aspects)}
        for row in frame.itertuples()
        if row.aspects
    ]
    records, failed, last_error = api.analyze_all(
        cfg["api"],
        jobs,
        batch_size=cfg["batch_size"],
        progress=on_progress,
    )
    if not records:
        raise RuntimeError(f"The model returned no predictions. {last_error}".strip())
    scored = pd.DataFrame(records).merge(
        frame[["comment_id", "author", "clean", "likes", "published", "source"]],
        on="comment_id",
        how="left",
    )
    scored = scored.rename(columns={"clean": "comment"})
    scored["published"] = pd.to_datetime(scored["published"], utc=True, errors="coerce")
    scored["aspect_key"] = scored["aspect"].str.lower()
    return scored, failed, last_error


def run(cfg):
    started = time.time()
    bar = st.progress(0.05, text="Reading YouTube…")
    video, raw, live = collect(
        cfg["key"], cfg["url"], cfg["source"], cfg["max_items"], cfg["order"], cfg["replies"]
    )
    bar.progress(0.25, text="Finding aspects in each message…")
    frame, fetched = prepare(raw, cfg)
    bar.progress(0.4, text="Scoring sentiment with AT-KAN-DGSR…")

    def tick(fraction):
        bar.progress(0.4 + 0.6 * fraction, text="Scoring sentiment with AT-KAN-DGSR…")

    scored, failed, last_error = score_frame(frame, cfg, tick)
    bar.empty()
    return {
        "video": video,
        "df": scored,
        "live": live,
        "cfg": cfg,
        "meta": {
            "fetched": fetched,
            "kept": len(frame),
            "failed": failed,
            "last_error": last_error,
            "seconds": time.time() - started,
            "engine": asp.ASPECT_ENGINE,
            "model": cfg["model_info"],
        },
    }


def per_message(frame):
    """One sentiment per comment: the aspect the model is most confident about."""
    return frame.loc[frame.groupby("comment_id")["confidence"].idxmax()].copy()


def aspect_table(frame):
    ranked = frame[frame["aspect_key"] != "overall"]
    if ranked.empty:
        ranked = frame
    summary = (
        ranked.groupby("aspect_key")
        .agg(
            aspect=("aspect", lambda series: series.value_counts().index[0]),
            mentions=("score", "size"),
            avg_score=("score", "mean"),
            likes=("likes", "sum"),
            positive=("sentiment", lambda series: int((series == "positive").sum())),
            neutral=("sentiment", lambda series: int((series == "neutral").sum())),
            negative=("sentiment", lambda series: int((series == "negative").sum())),
        )
        .reset_index()
        .sort_values("mentions", ascending=False)
    )
    return summary


def pull_live(result):
    live = result["live"]
    chat_id = live.get("chat_id")
    if not chat_id:
        return []
    rows, token, poll_ms = yt.fetch_live_chat(
        result["cfg"]["key"],
        chat_id,
        max_messages=200,
        page_token=live.get("page_token"),
    )
    live["page_token"] = token or live.get("page_token")
    live["poll_ms"] = poll_ms
    return rows


def watch_live(result):
    interval = max(8, int((result["live"].get("poll_ms") or 8000) / 1000))

    @st.fragment(run_every=interval)
    def _tick():
        current = st.session_state.get("result")
        if not current or not st.session_state.get("watch_live"):
            return
        if st.session_state.get("watch_busy"):
            return
        try:
            incoming = pull_live(current)
        except yt.YouTubeError as exc:
            st.caption(f"Live chat: {exc}")
            return
        seen = set(current["df"]["comment_id"])
        incoming = [row for row in incoming if row.get("comment_id") not in seen]
        if not incoming:
            st.caption("Watching the live chat. No new messages on the last check.")
            return
        st.session_state["watch_busy"] = True
        try:
            frame, _fetched = prepare(incoming, current["cfg"])
            extra, failed, last_error = score_frame(frame, current["cfg"])
            current["df"] = pd.concat([current["df"], extra], ignore_index=True)
            current["meta"]["failed"] = current["meta"].get("failed", 0) + failed
            if last_error:
                current["meta"]["last_error"] = last_error
            st.session_state["result"] = current
        except Exception as exc:  # noqa: BLE001
            st.caption(str(exc))
            return
        finally:
            st.session_state["watch_busy"] = False
        st.rerun()

    _tick()


def render(result):
    video, frame, meta = result["video"], result["df"], result["meta"]
    info = meta.get("model") or {}

    left, right = st.columns([1, 5])
    if video.get("thumbnail"):
        left.image(video["thumbnail"])
    right.subheader(video.get("title") or "YouTube video")
    viewers = video.get("concurrent_viewers")
    viewer_bit = f" · {fmt(viewers)} watching" if viewers else ""
    right.caption(
        f"{KIND_LABEL.get(video.get('kind'), 'Video')} · {video.get('channel', '')} · "
        f"{fmt(video.get('views'))} views · {fmt(video.get('likes'))} likes · "
        f"{fmt(video.get('comment_count'))} comments{viewer_bit}"
    )
    device = info.get("device", "")
    right.caption(f"Sentiment model: AT-KAN-DGSR · at_kan_dgsr_full.pt{(' · ' + device) if device else ''}")

    if result["live"].get("chat_id") and video.get("kind") == "live":
        st.toggle("Watch live chat", key="watch_live", help="Scores new chat messages with the same model.")
        if st.session_state.get("watch_live"):
            watch_live(result)
    if result["live"].get("note"):
        st.caption(result["live"]["note"])

    with st.expander("Filter this run", expanded=False):
        min_conf = st.slider("Minimum model confidence (%)", 0, 100, 0)
    view = frame[(frame["confidence"] * 100 >= min_conf)].copy()
    if view.empty:
        st.warning("Nothing left after that confidence filter.")
        return

    messages = per_message(view)
    positive = (messages["sentiment"] == "positive").mean()
    negative = (messages["sentiment"] == "negative").mean()
    aspects = aspect_table(view)

    metrics = st.columns(5)
    metrics[0].metric("Messages", fmt(messages["comment_id"].nunique()))
    metrics[1].metric("Positive", f"{positive * 100:.0f}%")
    metrics[2].metric("Negative", f"{negative * 100:.0f}%")
    metrics[3].metric("Net sentiment", f"{(positive - negative) * 100:+.0f}%")
    metrics[4].metric("Aspects", fmt(aspects["aspect_key"].nunique()))
    if meta.get("failed"):
        st.warning(f"{meta['failed']} message(s) were not scored. {meta.get('last_error', '')}")
    if meta.get("engine") == "regex":
        st.caption("Aspect phrases are coming from a simple fallback. Install spaCy (`python -m spacy download en_core_web_sm`) for better aspect names. Sentiment is still your model.")

    overview, aspect_tab, message_tab, export_tab = st.tabs(["Overview", "Aspects", "Messages", "Export"])

    with overview:
        pie_col, hist_col = st.columns(2)
        counts = messages["sentiment"].value_counts().reindex(ORDER).fillna(0).reset_index()
        counts.columns = ["sentiment", "count"]
        with pie_col:
            show(px.pie(counts, names="sentiment", values="count", hole=0.55, color="sentiment",
                        color_discrete_map=COLORS, title="Sentiment of messages"))
        with hist_col:
            show(px.histogram(messages, x="score", color="sentiment", nbins=24, color_discrete_map=COLORS,
                              category_orders={"sentiment": ORDER},
                              title="Score (positive probability − negative probability)"))

        timed = messages.dropna(subset=["published"])
        if len(timed) >= 2:
            span = timed["published"].max() - timed["published"].min()
            freq, label = ("min", "minute") if span <= pd.Timedelta(hours=6) else ("h", "hour")
            if span > pd.Timedelta(days=2):
                freq, label = "D", "day"
            timed = timed.copy()
            timed["period"] = timed["published"].dt.floor(freq)
            by_time = timed.groupby(["period", "sentiment"]).size().reset_index(name="messages")
            trend = timed.groupby("period")["score"].mean().reset_index()
            time_left, time_right = st.columns(2)
            with time_left:
                show(px.bar(by_time, x="period", y="messages", color="sentiment", color_discrete_map=COLORS,
                            category_orders={"sentiment": ORDER}, title=f"Messages per {label}"))
            with time_right:
                line = px.line(trend, x="period", y="score", markers=True, title=f"Average score per {label}")
                line.update_yaxes(range=[-1, 1])
                show(line)

        if not aspects.empty:
            pool = aspects[aspects["mentions"] >= 2] if (aspects["mentions"] >= 2).any() else aspects
            top = aspects.iloc[0]
            best = pool.sort_values("avg_score").iloc[-1]
            worst = pool.sort_values("avg_score").iloc[0]
            st.markdown(
                f"Most discussed: **{top['aspect']}** ({int(top['mentions'])} mentions). "
                f"Most positive: **{best['aspect']}** ({best['avg_score']:+.2f}). "
                f"Most negative: **{worst['aspect']}** ({worst['avg_score']:+.2f})."
            )

    with aspect_tab:
        if aspects.empty:
            st.info("No aspect was mentioned often enough to chart.")
        else:
            top_n = st.slider("Aspects to show", 5, 25, 12)
            subset = aspects.head(top_n)
            melted = subset.melt(id_vars="aspect", value_vars=ORDER, var_name="sentiment", value_name="count")
            show(px.bar(
                melted, y="aspect", x="count", color="sentiment", orientation="h",
                color_discrete_map=COLORS,
                category_orders={"sentiment": ORDER, "aspect": subset["aspect"].tolist()[::-1]},
                title="What people mention, and how the model scored it",
            ))
            eligible = aspects[aspects["mentions"] >= 2]
            if eligible.empty:
                eligible = aspects
            positive_aspects = eligible.sort_values("avg_score", ascending=False).head(8)
            negative_aspects = eligible.sort_values("avg_score").head(8)
            good_col, bad_col = st.columns(2)
            with good_col:
                show(px.bar(positive_aspects.sort_values("avg_score"), x="avg_score", y="aspect", orientation="h",
                            title="Higher scores", color_discrete_sequence=[COLORS["positive"]]))
            with bad_col:
                show(px.bar(negative_aspects.sort_values("avg_score", ascending=False), x="avg_score", y="aspect",
                            orientation="h", title="Lower scores", color_discrete_sequence=[COLORS["negative"]]))
            choice = st.selectbox("Read messages for one aspect", aspects["aspect"].tolist())
            picked = view[view["aspect_key"] == choice.lower()].sort_values(["likes", "confidence"], ascending=False)
            st.caption(f"{len(picked)} mentions · average score {picked['score'].mean():+.2f}")
            preview = picked[["comment", "sentiment", "confidence", "source", "likes"]].head(40).copy()
            preview["confidence"] = (preview["confidence"] * 100).round(1)
            table(preview)

    with message_tab:
        search_col, sentiment_col = st.columns([2, 1])
        search = search_col.text_input("Search", placeholder="battery, host, price…")
        chosen_sentiment = sentiment_col.multiselect("Sentiment", ORDER, default=ORDER)
        shown = messages[messages["sentiment"].isin(chosen_sentiment)]
        if search:
            shown = shown[shown["comment"].str.contains(search, case=False, na=False, regex=False)]
        st.caption(f"{len(shown)} messages")
        display = shown[["comment", "aspect", "sentiment", "confidence", "score", "source", "likes", "published", "author"]].copy()
        display["confidence"] = (display["confidence"] * 100).round(1)
        display["score"] = display["score"].round(3)
        sort_col = "likes" if display["likes"].max() > 0 else "published"
        table(display.sort_values(sort_col, ascending=False))

    with export_tab:
        st.download_button(
            "Download message scores (CSV)",
            view.drop(columns=["aspect_key"]).to_csv(index=False).encode("utf-8"),
            "sentiment_results.csv",
            "text/csv",
        )
        st.download_button(
            "Download aspect summary (CSV)",
            aspects.to_csv(index=False).encode("utf-8"),
            "aspect_summary.csv",
            "text/csv",
        )
        st.caption(
            f"{meta['fetched']} fetched → {meta['kept']} kept → {messages['comment_id'].nunique()} scored "
            f"in {meta['seconds']:.0f}s. Messages are trimmed to about 280 characters because the model reads 64 tokens."
        )


def sidebar():
    with st.sidebar:
        st.header("Analyze")
        base = st.text_input("Model API", os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:8000"))
        info = cached_health(base)
        if info and (info.get("checkpoint") == "at_kan_dgsr_full.pt" or info.get("model") == "AT-KAN-DGSR"):
            st.caption(f"Model ready · {info.get('device', 'cpu')}")
        elif info:
            st.caption("That API is not at_kan_dgsr_full.pt.")
        else:
            st.caption("Model API is offline. Start Backend/Main.py on port 8000.")

        key = st.text_input("YouTube API key", os.getenv("YOUTUBE_API_KEY", ""), type="password")
        url = st.text_input("Video or live URL", placeholder="https://www.youtube.com/watch?v=…")
        source = st.selectbox("Read", ["Auto", "Comments", "Live chat", "Comments and live chat"])
        max_items = st.slider("How many", 50, 500, 150, 50)
        with st.expander("More options"):
            order = st.selectbox("Comment order", ["relevance", "time"])
            replies = st.checkbox("Include replies", value=False)
            english_only = st.checkbox("English only", value=True)
            min_words = st.slider("Minimum words", 1, 8, 3)
            max_aspects = st.slider("Aspects per message", 1, 5, 3)
            manual = st.text_input("Always track", placeholder="battery, price, host")
            batch_size = st.slider("Messages per model request", 4, 32, 16)
        go = st.button("Analyze", type="primary", use_container_width=True)
    return {
        "go": go,
        "api": base.strip(),
        "key": key.strip(),
        "url": url.strip(),
        "source": source,
        "max_items": max_items,
        "order": order,
        "replies": replies,
        "english_only": english_only,
        "min_words": min_words,
        "max_aspects": max_aspects,
        "manual": [part.strip() for part in manual.split(",") if part.strip()],
        "batch_size": batch_size,
    }


def main():
    st.title("YouTube sentiment")
    st.caption("Comments and live chat, scored by your AT-KAN-DGSR model.")
    cfg = sidebar()
    if cfg.pop("go"):
        problem = None
        if not cfg["key"]:
            problem = "Add your YouTube Data API key in the sidebar."
        elif not cfg["url"]:
            problem = "Paste a YouTube video or live-stream URL."
        if problem:
            st.error(problem)
        else:
            try:
                cfg["model_info"] = require_model(cfg["api"])
                st.session_state["result"] = run(cfg)
                st.session_state["watch_live"] = False
            except (yt.YouTubeError, RuntimeError) as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Something went wrong: {exc}")

    result = st.session_state.get("result")
    if not result:
        st.info("Paste a video or live-stream URL in the sidebar and press Analyze.")
        return
    render(result)


main()
