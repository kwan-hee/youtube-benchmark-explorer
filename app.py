"""
YouTube 벤치마킹 채널 탐색기
- 키워드별로 영상을 검색하고, 조회수/구독자 비율이 좋은 채널을 찾아냅니다.
- 파일 기반 캐시로 동일 요청 반복 시 API 비용을 절약합니다.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import streamlit as st


YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
DEFAULT_DAILY_QUOTA = 10_000
SEARCH_COST_PER_CALL = 100
CHANNELS_COST_PER_CALL = 1
VIDEO_DURATION = "short"  # any | short(<4분) | medium(4~20분) | long(>20분)
KEYWORD_SUFFIX = " #shorts"  # 검색 쿼리 끝에 자동으로 붙여 Shorts 콘텐츠 정확도 향상
CACHE_PATH = Path(".cache") / "youtube_cache.json"
API_KEY_PATH = Path(".cache") / "api_key.txt"


# ---------- API Key 영속 저장 ----------

def load_saved_api_key() -> str:
    if API_KEY_PATH.exists():
        try:
            return API_KEY_PATH.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def save_api_key(key: str):
    try:
        API_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        API_KEY_PATH.write_text(key, encoding="utf-8")
    except OSError:
        pass


def delete_saved_api_key():
    try:
        if API_KEY_PATH.exists():
            API_KEY_PATH.unlink()
    except OSError:
        pass


# ---------- 데이터 모델 ----------

@dataclass
class VideoHit:
    video_id: str
    title: str
    channel_id: str
    channel_title: str
    published_at: str
    keyword: str


@dataclass
class ChannelStat:
    channel_id: str
    title: str
    subscriber_count: int
    hidden_subscriber: bool


# ---------- 캐시 ----------

class Cache:
    """파일 기반 영속 캐시. 키워드 검색 / 채널 / 영상 결과를 JSON으로 저장한다."""

    def __init__(self, path: Path = CACHE_PATH, ttl_seconds: int = 86400):
        self.path = path
        self.ttl = ttl_seconds
        self.enabled = True
        self.hits = 0
        self.misses = 0
        self.units_saved_this_run = 0
        self._data: dict = {}
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self._data, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError:
            pass

    def get(self, key: str):
        if not self.enabled:
            return None
        entry = self._data.get(key)
        if not entry:
            self.misses += 1
            return None
        if time.time() > entry.get("expires_at", 0):
            self._data.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return entry["data"]

    def set(self, key: str, value):
        if not self.enabled:
            return
        self._data[key] = {
            "expires_at": time.time() + self.ttl,
            "data": value,
        }
        self._save()

    def clear(self):
        self._data = {}
        try:
            if self.path.exists():
                self.path.unlink()
        except OSError:
            pass
        self.reset_stats()

    def reset_stats(self):
        self.hits = 0
        self.misses = 0
        self.units_saved_this_run = 0

    def reset_run_stats(self):
        self.units_saved_this_run = 0

    @property
    def num_entries(self) -> int:
        now = time.time()
        return sum(1 for e in self._data.values() if e.get("expires_at", 0) > now)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total * 100) if total else 0.0


# ---------- YouTube API 호출 ----------

class YouTubeAPIError(Exception):
    """초보자에게 보여주기 좋은 형태의 에러"""

    def __init__(self, friendly_message: str, raw: str = ""):
        super().__init__(friendly_message)
        self.friendly_message = friendly_message
        self.raw = raw


def _humanize_error(status_code: int, payload: dict) -> str:
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    reason = ""
    if error.get("errors"):
        reason = error["errors"][0].get("reason", "")
    message = error.get("message", "알 수 없는 오류입니다.")

    if status_code == 400 and reason in {"keyInvalid", "badRequest"}:
        return (
            "API 키가 올바르지 않습니다. 사이드바에 입력한 키를 다시 확인해 주세요.\n"
            "Google Cloud Console > API 및 서비스 > 사용자 인증 정보에서 다시 발급받을 수 있어요."
        )
    if status_code == 403 and reason in {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}:
        return (
            "오늘 사용할 수 있는 YouTube API 한도를 모두 사용했어요.\n"
            "내일 다시 시도하거나, Google Cloud Console에서 한도 증액을 신청해 주세요.\n"
            "💡 캐시를 켜두면 같은 키워드 재검색 시 비용이 0이라 한도를 아낄 수 있어요."
        )
    if status_code == 403 and reason == "accessNotConfigured":
        return (
            "이 프로젝트에서 YouTube Data API v3가 아직 켜져 있지 않아요.\n"
            "Google Cloud Console > API 라이브러리에서 'YouTube Data API v3'를 활성화해 주세요."
        )
    if status_code == 403 and reason == "forbidden":
        return "이 API 키로는 접근이 허용되지 않은 요청이에요. 키 제한 설정을 확인해 주세요."
    if status_code == 404:
        return "요청한 리소스를 찾을 수 없어요. 키워드나 채널을 다시 확인해 주세요."
    if status_code >= 500:
        return "YouTube 서버 쪽에서 일시적인 오류가 발생했어요. 잠시 후 다시 시도해 주세요."

    return f"YouTube API 호출에서 오류가 발생했어요: {message}"


def _request(endpoint: str, params: dict) -> dict:
    try:
        resp = requests.get(f"{YOUTUBE_API_BASE}/{endpoint}", params=params, timeout=15)
    except requests.exceptions.ConnectionError:
        raise YouTubeAPIError("인터넷 연결이 끊어졌어요. 네트워크 상태를 확인해 주세요.")
    except requests.exceptions.Timeout:
        raise YouTubeAPIError("YouTube API 응답이 너무 늦어요. 잠시 후 다시 시도해 주세요.")

    if resp.status_code != 200:
        try:
            payload = resp.json()
        except ValueError:
            payload = {}
        raise YouTubeAPIError(_humanize_error(resp.status_code, payload), raw=resp.text)

    return resp.json()


def search_videos(
    api_key: str, keyword: str, max_results: int = 25, cache: Cache | None = None
) -> list[VideoHit]:
    query = f"{keyword}{KEYWORD_SUFFIX}"
    cache_key = f"search:{query}:{max_results}:{VIDEO_DURATION}"
    if cache:
        cached = cache.get(cache_key)
        if cached is not None:
            cache.units_saved_this_run += SEARCH_COST_PER_CALL
            return [VideoHit(**h) for h in cached]

    params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "videoDuration": VIDEO_DURATION,
        "maxResults": min(max_results, 10),
        "order": "viewCount",
        "key": api_key,
    }
    data = _request("search", params)
    hits: list[VideoHit] = []
    for item in data.get("items", []):
        vid = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if not vid:
            continue
        hits.append(
            VideoHit(
                video_id=vid,
                title=snippet.get("title", ""),
                channel_id=snippet.get("channelId", ""),
                channel_title=snippet.get("channelTitle", ""),
                published_at=snippet.get("publishedAt", ""),
                keyword=keyword,
            )
        )
    if cache:
        cache.set(cache_key, [asdict(h) for h in hits])
    return hits


def fetch_videos_stats(
    api_key: str, video_ids: Iterable[str], cache: Cache | None = None
) -> dict[str, int]:
    ids = [v for v in video_ids if v]
    stats: dict[str, int] = {}
    missing: list[str] = []

    if cache:
        for vid in ids:
            cached = cache.get(f"video:{vid}")
            if cached is not None:
                stats[vid] = cached
            else:
                missing.append(vid)
    else:
        missing = ids

    for i in range(0, len(missing), 50):
        chunk = missing[i : i + 50]
        params = {
            "part": "statistics",
            "id": ",".join(chunk),
            "key": api_key,
        }
        data = _request("videos", params)
        for item in data.get("items", []):
            view_count = int(item.get("statistics", {}).get("viewCount", 0))
            stats[item["id"]] = view_count
            if cache:
                cache.set(f"video:{item['id']}", view_count)
    return stats


def fetch_channels(
    api_key: str, channel_ids: Iterable[str], cache: Cache | None = None
) -> dict[str, ChannelStat]:
    ids = list({c for c in channel_ids if c})
    result: dict[str, ChannelStat] = {}
    missing: list[str] = []

    if cache:
        for cid in ids:
            cached = cache.get(f"channel:{cid}")
            if cached is not None:
                result[cid] = ChannelStat(**cached)
            else:
                missing.append(cid)
    else:
        missing = ids

    for i in range(0, len(missing), 50):
        chunk = missing[i : i + 50]
        params = {
            "part": "snippet,statistics",
            "id": ",".join(chunk),
            "key": api_key,
        }
        data = _request("channels", params)
        for item in data.get("items", []):
            stats = item.get("statistics", {})
            hidden = bool(stats.get("hiddenSubscriberCount", False))
            subs = int(stats.get("subscriberCount", 0)) if not hidden else 0
            stat = ChannelStat(
                channel_id=item["id"],
                title=item.get("snippet", {}).get("title", ""),
                subscriber_count=subs,
                hidden_subscriber=hidden,
            )
            result[item["id"]] = stat
            if cache:
                cache.set(f"channel:{item['id']}", asdict(stat))
    return result


# ---------- 메인 로직 ----------

def run_search(
    api_key: str,
    keywords: list[str],
    min_subs: int,
    max_subs: int,
    min_ratio: float,
    per_keyword_results: int,
    cache: Cache | None = None,
    progress_cb=None,
) -> tuple[pd.DataFrame, int]:
    """검색 실행. (결과 DF, 실제 사용 API units) 반환."""
    all_hits: list[VideoHit] = []
    total = len(keywords)
    actual_units = 0

    if cache:
        cache.reset_run_stats()

    for idx, kw in enumerate(keywords, start=1):
        if progress_cb:
            progress_cb(idx, total, f"'{kw}' 검색 중...")
        hits_before = cache.units_saved_this_run if cache else 0
        hits = search_videos(api_key, kw, max_results=per_keyword_results, cache=cache)
        # 캐시 적중이 아니었으면 100 units 사용
        if cache and cache.units_saved_this_run == hits_before:
            actual_units += SEARCH_COST_PER_CALL
        elif not cache:
            actual_units += SEARCH_COST_PER_CALL
        all_hits.extend(hits)
        time.sleep(0.05)

    if not all_hits:
        return pd.DataFrame(), actual_units

    if progress_cb:
        progress_cb(total, total, "영상 조회수 가져오는 중...")
    # 영상/채널은 50개당 1 unit이라 비용이 매우 낮아 actual_units 추정에서는 생략한다.
    video_views = fetch_videos_stats(
        api_key, [h.video_id for h in all_hits], cache=cache
    )

    if progress_cb:
        progress_cb(total, total, "채널 구독자 수 가져오는 중...")
    channels = fetch_channels(api_key, [h.channel_id for h in all_hits], cache=cache)

    rows = []
    for hit in all_hits:
        ch = channels.get(hit.channel_id)
        if not ch or ch.hidden_subscriber or ch.subscriber_count == 0:
            continue
        if not (min_subs <= ch.subscriber_count <= max_subs):
            continue
        views = video_views.get(hit.video_id, 0)
        ratio = views / ch.subscriber_count if ch.subscriber_count else 0.0
        if ratio < min_ratio:
            continue

        try:
            published_dt = datetime.fromisoformat(hit.published_at.replace("Z", "+00:00"))
            published_str = published_dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
        except ValueError:
            published_str = hit.published_at[:10]

        rows.append(
            {
                "채널명": ch.title,
                "구독자 수": ch.subscriber_count,
                "대표 영상 제목": hit.title,
                "조회수": views,
                "조회수/구독자 비율": round(ratio, 2),
                "매칭 키워드": hit.keyword,
                "게시일": published_str,
                "영상 링크": f"https://www.youtube.com/watch?v={hit.video_id}",
                "채널 링크": f"https://www.youtube.com/channel/{ch.channel_id}",
            }
        )

    if not rows:
        return pd.DataFrame(), actual_units

    df = pd.DataFrame(rows)
    df = df.sort_values("조회수/구독자 비율", ascending=False).reset_index(drop=True)
    df = df.drop_duplicates(subset=["채널명"], keep="first").reset_index(drop=True)
    return df, actual_units


# ---------- UI ----------

def _inject_dark_css():
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp {
            background: linear-gradient(180deg, #0e1117 0%, #161a23 100%);
            color: #e6e6e6;
        }
        section[data-testid="stSidebar"] {
            background-color: #161a23;
            border-right: 1px solid #2a2f3a;
        }
        h1, h2, h3 { color: #f5f5f7; letter-spacing: -0.02em; }
        .metric-card {
            background: #1c2230;
            border: 1px solid #2a2f3a;
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.25);
        }
        .metric-label { color: #8a93a6; font-size: 12px; margin-bottom: 4px; }
        .metric-value { color: #f5f5f7; font-size: 22px; font-weight: 600; }
        .metric-value.good { color: #34d399; }
        .stDataFrame { border: 1px solid #2a2f3a; border-radius: 10px; }
        .stButton > button {
            background: linear-gradient(180deg, #4f46e5 0%, #4338ca 100%);
            color: #fff;
            border: none;
            border-radius: 8px;
            padding: 0.55rem 1.4rem;
            font-weight: 600;
        }
        .stButton > button:hover { filter: brightness(1.1); }
        textarea, input { background-color: #0f1320 !important; color: #f5f5f7 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric(col, label: str, value: str, hint: str = "", good: bool = False):
    cls = "metric-value good" if good else "metric-value"
    html = f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="{cls}">{value}</div>
      {f'<div class="metric-label" style="margin-top:6px">{hint}</div>' if hint else ''}
    </div>
    """
    col.markdown(html, unsafe_allow_html=True)


def get_cache() -> Cache:
    if "cache" not in st.session_state:
        st.session_state.cache = Cache()
    return st.session_state.cache


def main():
    st.set_page_config(
        page_title="YouTube 벤치마킹 채널 탐색기",
        page_icon="📺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_dark_css()

    # 일일 사용량 (실제 사용 단위 기준)
    today = datetime.now(timezone.utc).date().isoformat()
    if "quota_used_today" not in st.session_state or st.session_state.get("quota_date") != today:
        st.session_state.quota_used_today = 0
        st.session_state.quota_date = today

    cache = get_cache()

    # ----- 사이드바 -----
    with st.sidebar:
        st.markdown("### 🔑 API 설정")

        saved_key = load_saved_api_key()
        api_key = st.text_input(
            "YouTube API Key",
            value=saved_key,
            type="password",
            help="Google Cloud Console > API 및 서비스 > 사용자 인증 정보에서 발급받은 키",
        )

        remember = st.checkbox(
            "이 컴퓨터에 키 저장",
            value=bool(saved_key),
            help="체크하면 새로고침해도 키가 그대로 남습니다. 로컬 파일(.cache/api_key.txt)에 평문으로 저장돼요.",
        )

        if remember and api_key:
            if api_key != saved_key:
                save_api_key(api_key)
        elif not remember and saved_key:
            delete_saved_api_key()

        if saved_key and not remember:
            st.caption("ℹ️ 저장된 키를 방금 삭제했어요.")
        elif remember and api_key:
            st.caption("💾 키가 저장되어 있어요. 다음 실행 때 자동으로 채워집니다.")

        st.markdown("### 🔎 검색 키워드")
        st.caption(
            "💡 **\"검색 많이\"보다 \"좋은 키워드\"가 훨씬 중요합니다.**  \n"
            "타깃 시청자가 실제로 검색할 법한 구체적 표현을 골라보세요."
        )
        keywords_raw = st.text_area(
            "키워드 (한 줄에 하나씩)",
            height=160,
            placeholder="부업 현실\n자취 1년차\n홈카페 루틴\n재테크 꿀팁\n주식 초보",
            help="너무 일반적인 단어(예: '브이로그')보다 \"부업 현실\", \"자취 1년차\"처럼 구체적인 표현이 효율적입니다.",
        )

        per_keyword_results = st.slider(
            "키워드당 검색 결과 수",
            min_value=1,
            max_value=10,
            value=10,
            step=1,
            help="YouTube search.list maxResults 상한이 10으로 설정되어 있습니다.",
        )

        st.markdown("### 🎯 필터")
        col_a, col_b = st.columns(2)
        with col_a:
            min_subs = st.number_input(
                "최소 구독자",
                min_value=0,
                value=1000,
                step=1000,
                format="%d",
            )
        with col_b:
            max_subs = st.number_input(
                "최대 구독자",
                min_value=0,
                value=100_000,
                step=1000,
                format="%d",
            )

        min_ratio = st.number_input(
            "최소 조회수/구독자 비율",
            min_value=0.0,
            value=2.0,
            step=0.5,
            help="예: 2.0 = 영상 조회수가 구독자 수의 2배 이상",
        )

        st.markdown("### 💾 캐시 설정")
        use_cache = st.checkbox(
            "캐시 사용",
            value=True,
            help="같은 키워드/채널을 다시 조회할 때 API를 호출하지 않고 저장된 결과를 씁니다.",
        )
        cache_ttl_hours = st.slider(
            "캐시 유효 기간 (시간)",
            min_value=1,
            max_value=72,
            value=24,
            help="유효 기간이 지난 캐시는 자동으로 갱신됩니다.",
        )
        cache.enabled = use_cache
        cache.ttl = cache_ttl_hours * 3600

        st.caption(
            f"📦 저장된 항목: **{cache.num_entries}개**  ·  "
            f"적중률: **{cache.hit_rate:.0f}%**  ·  "
            f"누적 적중: **{cache.hits}** / 미스: **{cache.misses}**"
        )

        clear_col, _ = st.columns([1, 1])
        with clear_col:
            if st.button("🗑️ 캐시 초기화", use_container_width=True):
                cache.clear()
                st.success("캐시를 모두 비웠어요.")
                st.rerun()

        st.markdown("---")
        st.caption("💡 같은 키워드를 자주 돌리면 캐시 덕에 한도가 거의 안 줄어요.")

    # ----- 상단 헤더 -----
    st.title("📺 YouTube 벤치마킹 채널 탐색기")
    st.caption(
        "구독자 대비 조회수가 높은 '터지는 채널'을 키워드 기반으로 찾아냅니다."
    )

    keywords = [k.strip() for k in keywords_raw.splitlines() if k.strip()]
    num_keywords = len(keywords)

    # 캐시가 있을 때, 각 키워드별 검색 결과가 캐시에 있는지 확인하여 예상 비용 보정
    cached_keyword_count = 0
    if use_cache and num_keywords > 0:
        for kw in keywords:
            key = f"search:{kw}{KEYWORD_SUFFIX}:{per_keyword_results}:{VIDEO_DURATION}"
            entry = cache._data.get(key)
            if entry and entry.get("expires_at", 0) > time.time():
                cached_keyword_count += 1

    worst_cost = num_keywords * SEARCH_COST_PER_CALL
    estimated_cost = (num_keywords - cached_keyword_count) * SEARCH_COST_PER_CALL
    remaining = max(DEFAULT_DAILY_QUOTA - st.session_state.quota_used_today, 0)

    c1, c2, c3, c4 = st.columns(4)
    _metric(c1, "검색 키워드 수", f"{num_keywords}개")

    if cached_keyword_count > 0:
        hint = f"캐시 적중 {cached_keyword_count}/{num_keywords}건 → {worst_cost - estimated_cost} unit 절약"
    else:
        hint = f"검색 {SEARCH_COST_PER_CALL}/호출 (캐시 적중 시 0)"
    _metric(
        c2,
        "예상 API 비용",
        f"{estimated_cost:,} unit",
        hint=hint,
        good=cached_keyword_count > 0,
    )

    _metric(c3, "일일 한도", f"{DEFAULT_DAILY_QUOTA:,} unit", hint="YouTube API 기본 한도")
    _metric(
        c4,
        "오늘 남은 횟수",
        f"{remaining:,} unit",
        hint=f"이번 세션 누적 사용 {st.session_state.quota_used_today:,}",
    )

    st.markdown("")

    run_clicked = st.button("🚀 검색 시작", use_container_width=True)

    if run_clicked:
        if not api_key:
            st.error("사이드바에 YouTube API Key를 먼저 입력해 주세요.")
            return
        if not keywords:
            st.error("검색 키워드를 한 개 이상 입력해 주세요.")
            return
        if min_subs > max_subs:
            st.error("최소 구독자 수가 최대 구독자 수보다 큽니다. 값을 조정해 주세요.")
            return
        if estimated_cost > remaining:
            st.warning(
                f"예상 비용({estimated_cost:,} unit)이 오늘 남은 한도({remaining:,} unit)보다 큽니다. "
                "그래도 진행하지만 도중에 한도 초과 오류가 발생할 수 있어요."
            )

        progress = st.progress(0, text="준비 중...")

        def cb(i, total, msg):
            progress.progress(min(i / max(total, 1), 1.0), text=msg)

        try:
            with st.spinner("YouTube에서 데이터를 가져오는 중..."):
                df, actual_units = run_search(
                    api_key=api_key,
                    keywords=keywords,
                    min_subs=int(min_subs),
                    max_subs=int(max_subs),
                    min_ratio=float(min_ratio),
                    per_keyword_results=int(per_keyword_results),
                    cache=cache if use_cache else None,
                    progress_cb=cb,
                )
            progress.empty()
            st.session_state.quota_used_today += actual_units
            saved_units = cache.units_saved_this_run if use_cache else 0
        except YouTubeAPIError as e:
            progress.empty()
            st.error(f"❌ {e.friendly_message}")
            with st.expander("자세한 오류 메시지 보기"):
                st.code(e.raw or "(추가 정보 없음)")
            return
        except Exception as e:  # noqa: BLE001
            progress.empty()
            st.error(
                "예상하지 못한 오류가 발생했어요. 입력값을 다시 확인하거나, "
                "잠시 후 다시 시도해 주세요."
            )
            with st.expander("자세한 오류 메시지 보기"):
                st.code(repr(e))
            return

        # 결과 요약
        cost_cols = st.columns(3)
        _metric(cost_cols[0], "이번 검색 실제 비용", f"{actual_units:,} unit")
        _metric(
            cost_cols[1],
            "캐시로 절약한 비용",
            f"{saved_units:,} unit",
            hint="검색 캐시 적중분 기준",
            good=saved_units > 0,
        )
        _metric(
            cost_cols[2],
            "오늘 남은 횟수",
            f"{max(DEFAULT_DAILY_QUOTA - st.session_state.quota_used_today, 0):,} unit",
        )

        st.markdown("")

        if df.empty:
            st.info(
                "조건에 맞는 채널을 찾지 못했어요. "
                "구독자 범위를 넓히거나 비율 기준을 낮춰서 다시 시도해 보세요."
            )
            return

        st.success(f"✅ 조건에 맞는 채널 {len(df)}개를 찾았어요.")
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "구독자 수": st.column_config.NumberColumn(format="%d"),
                "조회수": st.column_config.NumberColumn(format="%d"),
                "조회수/구독자 비율": st.column_config.NumberColumn(format="%.2f"),
                "영상 링크": st.column_config.LinkColumn("영상 링크", display_text="▶️ 보기"),
                "채널 링크": st.column_config.LinkColumn("채널 링크", display_text="📺 채널"),
            },
        )

        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 결과 CSV 다운로드",
            data=csv,
            file_name=f"benchmark_channels_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "왼쪽에서 API Key와 키워드, 필터를 설정한 후 **검색 시작** 버튼을 눌러주세요."
        )


if __name__ == "__main__":
    main()
