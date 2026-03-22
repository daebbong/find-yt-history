"""
YouTube 시청 기록 검색 MCP 서버
=================================
Claude Code / Claude Desktop에서 "내가 본 영상에서 XX 찾아줘" 가능.

설치:
  pip install mcp[cli] sentence-transformers faiss-cpu yt-dlp

실행 (stdio, Claude Code용):
  python mcp_server.py

실행 (HTTP, 원격 접속용):
  python mcp_server.py --transport http --port 8080

Claude Code 설정 (~/.claude/claude_code_config.json 또는 프로젝트 .mcp.json):
  {
    "mcpServers": {
      "yt_history": {
        "command": "python",
        "args": ["/path/to/mcp_server.py"],
        "env": {
          "YT_HISTORY_DB": "/path/to/history.db",
          "YT_HISTORY_INDEX": "/path/to/index"
        }
      }
    }
  }
"""

import json
import os
import sqlite3
import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict
from mcp.server.fastmcp import FastMCP, Context

# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────

DEFAULT_DB = os.environ.get("YT_HISTORY_DB", "./history.db")
DEFAULT_INDEX = os.environ.get("YT_HISTORY_INDEX", "./index")
DEFAULT_MODEL = os.environ.get("YT_HISTORY_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")


# ──────────────────────────────────────────────
# Lifespan: 서버 시작 시 모델 & 인덱스 로드
# ──────────────────────────────────────────────

@asynccontextmanager
async def app_lifespan():
    """서버 생명주기 관리 — 모델과 인덱스를 한 번만 로드."""
    import numpy as np

    state = {"ready": False, "error": None}

    try:
        from sentence_transformers import SentenceTransformer
        import faiss

        db_path = DEFAULT_DB
        index_dir = Path(DEFAULT_INDEX)

        if not Path(db_path).exists():
            state["error"] = f"DB 파일 없음: {db_path}. ingest.py를 먼저 실행하세요."
            yield state
            return

        # 모델 로드
        model = SentenceTransformer(DEFAULT_MODEL)

        # FAISS 인덱스 로드
        chunk_index = None
        chunk_meta = []
        video_index = None
        video_meta = []

        chunk_path = index_dir / "chunks.faiss"
        if chunk_path.exists():
            chunk_index = faiss.read_index(str(chunk_path))
            with open(index_dir / "chunk_meta.json", "r") as f:
                chunk_meta = json.load(f)

        video_path = index_dir / "videos.faiss"
        if video_path.exists():
            video_index = faiss.read_index(str(video_path))
            with open(index_dir / "video_meta.json", "r") as f:
                video_meta = json.load(f)

        state.update({
            "ready": True,
            "model": model,
            "chunk_index": chunk_index,
            "chunk_meta": chunk_meta,
            "video_index": video_index,
            "video_meta": video_meta,
            "db_path": db_path,
            "np": np,
            "faiss": faiss,
        })

        yield state

    except ImportError as e:
        state["error"] = f"의존성 누락: {e}. pip install sentence-transformers faiss-cpu 필요."
        yield state
    except Exception as e:
        state["error"] = f"초기화 실패: {e}"
        yield state


# ──────────────────────────────────────────────
# MCP 서버 초기화
# ──────────────────────────────────────────────

mcp = FastMCP("yt_history_mcp", lifespan=app_lifespan)


# ──────────────────────────────────────────────
# 헬퍼 함수
# ──────────────────────────────────────────────

def _get_state(ctx: Context) -> dict:
    """lifespan 상태 가져오기 + 준비 상태 확인."""
    state = ctx.request_context.lifespan_state
    if not state.get("ready"):
        raise RuntimeError(state.get("error", "서버가 아직 준비되지 않았습니다."))
    return state


def _db_conn(state: dict) -> sqlite3.Connection:
    conn = sqlite3.connect(state["db_path"])
    conn.row_factory = sqlite3.Row
    return conn


def _format_timestamp(seconds: float) -> str:
    """초 → MM:SS 형식."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_duration(seconds: int | None) -> str:
    if not seconds:
        return "알 수 없음"
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}시간 {m}분"
    return f"{m}분 {s}초"


def _semantic_search(state: dict, query: str, index, meta: list, top_k: int, candidate_ids: set | None = None) -> list[dict]:
    """공통 시맨틱 검색 로직."""
    np = state["np"]
    model = state["model"]

    q_emb = model.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb, dtype="float32")

    search_k = min(top_k * 5, index.ntotal)
    scores, indices = index.search(q_emb, search_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        m = meta[idx]
        vid = m.get("video_id")
        if candidate_ids is not None and vid not in candidate_ids:
            continue
        results.append({**m, "score": float(score)})
        if len(results) >= top_k:
            break
    return results


# ──────────────────────────────────────────────
# Tool 1: 다각도 시맨틱 검색 (메인 도구)
# ──────────────────────────────────────────────

class YtSearchInput(BaseModel):
    """YouTube 시청 기록 다각도 검색 입력."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(
        ...,
        description="자연어 검색 쿼리. 장면 내용, 채널, 시청 시점 등을 자유롭게 기술. "
                    "예: '지난달 본 요리 채널에서 파스타 만드는 장면'",
        min_length=1,
        max_length=500,
    )
    channel: Optional[str] = Field(
        default=None,
        description="특정 채널명으로 필터링 (부분 매칭). 예: '백종원', 'Fireship'",
    )
    category: Optional[str] = Field(
        default=None,
        description="YouTube 카테고리 필터. 예: 'Education', 'Gaming', 'Music', "
                    "'Science & Technology', 'Howto & Style', 'Entertainment'",
    )
    watched_after: Optional[str] = Field(
        default=None,
        description="이 날짜 이후에 시청한 영상만 검색 (YYYY-MM-DD). 예: '2025-01-01'",
    )
    watched_before: Optional[str] = Field(
        default=None,
        description="이 날짜 이전에 시청한 영상만 검색 (YYYY-MM-DD). 예: '2025-06-01'",
    )
    top_k: int = Field(
        default=5,
        description="반환할 최대 결과 수",
        ge=1,
        le=20,
    )


@mcp.tool(
    name="yt_history_search",
    annotations={
        "title": "YouTube 시청 기록 다각도 검색",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def yt_history_search(params: YtSearchInput, ctx: Context) -> str:
    """내가 시청한 YouTube 영상을 자연어로 검색합니다.

    영상 내 자막 내용, 제목, 채널 특성, 카테고리, 시청 시점 등
    다양한 차원을 조합하여 가장 관련 있는 영상과 해당 타임스탬프를 찾습니다.

    Args:
        params (YtSearchInput): 검색 조건
            - query (str): 자연어 검색 쿼리
            - channel (Optional[str]): 채널명 필터
            - category (Optional[str]): 카테고리 필터
            - watched_after (Optional[str]): 시청일 시작 (YYYY-MM-DD)
            - watched_before (Optional[str]): 시청일 종료 (YYYY-MM-DD)
            - top_k (int): 최대 결과 수 (1-20)

    Returns:
        str: Markdown 형식의 검색 결과 (영상 제목, 채널, 타임스탬프, 딥링크 포함)
    """
    state = _get_state(ctx)
    conn = _db_conn(state)

    # 1. 메타데이터 필터로 후보 축소
    conditions, sql_params = [], []
    if params.channel:
        conditions.append("c.name LIKE ?")
        sql_params.append(f"%{params.channel}%")
    if params.category:
        conditions.append("v.category = ?")
        sql_params.append(params.category)
    if params.watched_after:
        conditions.append("v.watched_at >= ?")
        sql_params.append(params.watched_after)
    if params.watched_before:
        conditions.append("v.watched_at < ?")
        sql_params.append(params.watched_before)

    candidate_ids = None
    if conditions:
        where = " AND ".join(conditions)
        rows = conn.execute(
            f"SELECT v.video_id FROM videos v LEFT JOIN channels c ON v.channel_id = c.channel_id WHERE {where}",
            sql_params,
        ).fetchall()
        candidate_ids = {r["video_id"] for r in rows}
        if not candidate_ids:
            conn.close()
            return "필터 조건에 맞는 시청 기록이 없습니다. 조건을 완화해보세요."

    # 2. 자막 청크 시맨틱 검색
    chunk_results = []
    if state.get("chunk_index"):
        chunk_results = _semantic_search(
            state, params.query, state["chunk_index"], state["chunk_meta"],
            params.top_k * 3, candidate_ids,
        )

    # 3. 영상 단위 시맨틱 검색
    video_results = []
    if state.get("video_index"):
        video_results = _semantic_search(
            state, params.query, state["video_index"], state["video_meta"],
            params.top_k * 2, candidate_ids,
        )

    # 4. 합산 랭킹 (영상 단위)
    scored: dict[str, dict] = {}
    for r in chunk_results:
        vid = r["video_id"]
        if vid not in scored:
            scored[vid] = {
                "video_id": vid,
                "title": r.get("video_title", ""),
                "channel": r.get("channel_name", ""),
                "category": r.get("category", ""),
                "watched_at": r.get("watched_at", ""),
                "score": 0.0,
                "chunks": [],
            }
        scored[vid]["score"] += r["score"]
        scored[vid]["chunks"].append({
            "start": r.get("start_time", 0),
            "end": r.get("end_time", 0),
            "text": r.get("text", ""),
            "score": r["score"],
        })

    for r in video_results:
        vid = r["video_id"]
        if vid not in scored:
            scored[vid] = {
                "video_id": vid,
                "title": r.get("title", ""),
                "channel": r.get("channel_name", ""),
                "category": r.get("category", ""),
                "watched_at": r.get("watched_at", ""),
                "score": 0.0,
                "chunks": [],
            }
        scored[vid]["score"] += r["score"] * 0.7

    # 영상별 추가 메타 보강 (DB에서)
    for vid, item in scored.items():
        row = conn.execute(
            "SELECT duration, view_count, thumbnail FROM videos WHERE video_id = ?", (vid,)
        ).fetchone()
        if row:
            item["duration"] = row["duration"]
            item["view_count"] = row["view_count"]

    conn.close()

    # 정렬 & 상위 K개
    ranked = sorted(scored.values(), key=lambda x: x["score"], reverse=True)[:params.top_k]

    if not ranked:
        return "검색 결과가 없습니다. 다른 키워드나 조건으로 시도해보세요."

    # 5. Markdown 결과 포맷
    lines = [f"## 검색 결과: \"{params.query}\"\n"]
    if candidate_ids is not None:
        lines.append(f"*필터: {len(candidate_ids)}개 영상 중 검색*\n")

    for i, item in enumerate(ranked, 1):
        vid = item["video_id"]
        watched = item.get("watched_at", "")[:10]
        duration = _format_duration(item.get("duration"))
        views = f"{item.get('view_count', 0):,}" if item.get("view_count") else "N/A"

        lines.append(f"### {i}. {item['title']}")
        lines.append(f"- **채널**: {item['channel']}  |  **카테고리**: {item['category']}")
        lines.append(f"- **시청일**: {watched}  |  **길이**: {duration}  |  **조회수**: {views}")
        lines.append(f"- **영상 링크**: https://www.youtube.com/watch?v={vid}")

        # 매칭된 자막 장면
        chunks = sorted(item.get("chunks", []), key=lambda c: c["score"], reverse=True)[:3]
        if chunks:
            lines.append(f"- **매칭 장면**:")
            for c in chunks:
                t = int(c["start"])
                ts = _format_timestamp(c["start"])
                text_preview = c["text"][:100] + ("..." if len(c["text"]) > 100 else "")
                lines.append(f"  - [{ts}] {text_preview}")
                lines.append(f"    → https://youtu.be/{vid}?t={t}")
        lines.append("")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Tool 2: 시청 기록 통계/개요
# ──────────────────────────────────────────────

class YtStatsInput(BaseModel):
    """시청 기록 통계 조회 입력."""
    model_config = ConfigDict(extra="forbid")

    period: Optional[str] = Field(
        default=None,
        description="통계 기간 (YYYY-MM 또는 YYYY). 없으면 전체 기간.",
    )


@mcp.tool(
    name="yt_history_stats",
    annotations={
        "title": "YouTube 시청 기록 통계",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def yt_history_stats(params: YtStatsInput, ctx: Context) -> str:
    """시청 기록의 전체 통계를 제공합니다.

    총 시청 수, 카테고리별 분포, 가장 많이 본 채널,
    시청 기간별 통계 등 시청 패턴을 분석합니다.

    Args:
        params (YtStatsInput): 통계 조건
            - period (Optional[str]): 기간 필터 (YYYY-MM 또는 YYYY)

    Returns:
        str: Markdown 형식의 시청 통계 요약
    """
    state = _get_state(ctx)
    conn = _db_conn(state)

    where = ""
    sql_params: list = []
    if params.period:
        where = "WHERE v.watched_at LIKE ?"
        sql_params = [f"{params.period}%"]

    # 총 영상 수
    total = conn.execute(f"SELECT COUNT(*) FROM videos v {where}", sql_params).fetchone()[0]

    # 총 시청 시간
    total_duration = conn.execute(
        f"SELECT COALESCE(SUM(v.duration), 0) FROM videos v {where}", sql_params
    ).fetchone()[0]

    # 카테고리별 분포
    categories = conn.execute(f"""
        SELECT v.category, COUNT(*) as cnt
        FROM videos v {where}
        GROUP BY v.category ORDER BY cnt DESC LIMIT 10
    """, sql_params).fetchall()

    # 상위 채널
    top_channels = conn.execute(f"""
        SELECT c.name, COUNT(*) as cnt
        FROM videos v
        LEFT JOIN channels c ON v.channel_id = c.channel_id
        {where}
        GROUP BY c.name ORDER BY cnt DESC LIMIT 10
    """, sql_params).fetchall()

    # 자막 청크 수
    chunk_count = conn.execute("SELECT COUNT(*) FROM subtitle_chunks").fetchone()[0]

    conn.close()

    period_label = params.period or "전체"
    hours = total_duration // 3600
    minutes = (total_duration % 3600) // 60

    lines = [
        f"## 시청 기록 통계 ({period_label})\n",
        f"- **총 시청 영상**: {total:,}개",
        f"- **총 시청 시간**: {hours}시간 {minutes}분",
        f"- **인덱싱된 자막 청크**: {chunk_count:,}개\n",
        "### 카테고리별 분포",
    ]
    for row in categories:
        cat = row["category"] or "분류 없음"
        lines.append(f"- {cat}: {row['cnt']}개")

    lines.append("\n### 가장 많이 본 채널")
    for row in top_channels:
        name = row["name"] or "알 수 없음"
        lines.append(f"- {name}: {row['cnt']}개")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Tool 3: 채널 목록 조회
# ──────────────────────────────────────────────

class YtChannelsInput(BaseModel):
    """채널 목록 조회 입력."""
    model_config = ConfigDict(extra="forbid")

    search: Optional[str] = Field(
        default=None,
        description="채널명 검색어 (부분 매칭). 없으면 전체 채널 (시청 수 순).",
    )
    limit: int = Field(default=20, ge=1, le=100, description="최대 반환 수")


@mcp.tool(
    name="yt_history_channels",
    annotations={
        "title": "시청한 채널 목록",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def yt_history_channels(params: YtChannelsInput, ctx: Context) -> str:
    """내가 시청한 채널 목록을 조회합니다.

    채널별 시청 수, 카테고리 등을 확인하여
    어떤 채널을 많이 봤는지 파악할 수 있습니다.

    Args:
        params (YtChannelsInput): 조회 조건
            - search (Optional[str]): 채널명 검색어
            - limit (int): 최대 반환 수

    Returns:
        str: Markdown 형식의 채널 목록 (시청 수, 카테고리 포함)
    """
    state = _get_state(ctx)
    conn = _db_conn(state)

    if params.search:
        rows = conn.execute("""
            SELECT c.name, c.channel_id, COUNT(v.video_id) as watch_count,
                   GROUP_CONCAT(DISTINCT v.category) as categories
            FROM channels c
            JOIN videos v ON c.channel_id = v.channel_id
            WHERE c.name LIKE ?
            GROUP BY c.channel_id ORDER BY watch_count DESC LIMIT ?
        """, (f"%{params.search}%", params.limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT c.name, c.channel_id, COUNT(v.video_id) as watch_count,
                   GROUP_CONCAT(DISTINCT v.category) as categories
            FROM channels c
            JOIN videos v ON c.channel_id = v.channel_id
            GROUP BY c.channel_id ORDER BY watch_count DESC LIMIT ?
        """, (params.limit,)).fetchall()

    conn.close()

    if not rows:
        return "채널을 찾을 수 없습니다."

    lines = ["## 시청한 채널 목록\n"]
    for i, row in enumerate(rows, 1):
        cats = row["categories"] or "분류 없음"
        lines.append(f"{i}. **{row['name']}** — {row['watch_count']}개 시청 ({cats})")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Tool 4: 특정 영상 상세 조회
# ──────────────────────────────────────────────

class YtVideoDetailInput(BaseModel):
    """영상 상세 조회 입력."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    video_id: str = Field(
        ...,
        description="YouTube 영상 ID (11자리). 예: 'dQw4w9WgXcQ'",
        min_length=11,
        max_length=11,
    )


@mcp.tool(
    name="yt_history_video_detail",
    annotations={
        "title": "영상 상세 정보 조회",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def yt_history_video_detail(params: YtVideoDetailInput, ctx: Context) -> str:
    """특정 영상의 상세 정보와 자막 타임라인을 조회합니다.

    검색 결과에서 나온 영상의 전체 자막 구간,
    메타데이터, 관련 태그 등을 상세히 확인합니다.

    Args:
        params (YtVideoDetailInput): 조회 대상
            - video_id (str): YouTube 영상 ID

    Returns:
        str: Markdown 형식의 영상 상세 정보 (메타데이터 + 자막 타임라인)
    """
    state = _get_state(ctx)
    conn = _db_conn(state)

    video = conn.execute("""
        SELECT v.*, c.name as channel_name
        FROM videos v
        LEFT JOIN channels c ON v.channel_id = c.channel_id
        WHERE v.video_id = ?
    """, (params.video_id,)).fetchone()

    if not video:
        conn.close()
        return f"영상 ID '{params.video_id}'를 시청 기록에서 찾을 수 없습니다."

    chunks = conn.execute("""
        SELECT start_time, end_time, text
        FROM subtitle_chunks
        WHERE video_id = ?
        ORDER BY start_time
    """, (params.video_id,)).fetchall()

    conn.close()

    lines = [
        f"## {video['title']}\n",
        f"- **채널**: {video['channel_name']}",
        f"- **카테고리**: {video['category']}",
        f"- **시청일**: {video['watched_at'][:10] if video['watched_at'] else 'N/A'}",
        f"- **길이**: {_format_duration(video['duration'])}",
        f"- **조회수**: {video['view_count']:,}" if video['view_count'] else "- **조회수**: N/A",
        f"- **링크**: https://www.youtube.com/watch?v={params.video_id}",
    ]

    if video["tags"]:
        try:
            tags = json.loads(video["tags"])
            if tags:
                lines.append(f"- **태그**: {', '.join(tags[:15])}")
        except json.JSONDecodeError:
            pass

    if video["description"]:
        desc = video["description"][:300]
        lines.append(f"\n### 설명\n{desc}...")

    if chunks:
        lines.append(f"\n### 자막 타임라인 ({len(chunks)}개 구간)\n")
        for c in chunks:
            ts = _format_timestamp(c["start_time"])
            text_preview = c["text"][:120] + ("..." if len(c["text"]) > 120 else "")
            t = int(c["start_time"])
            lines.append(f"- **[{ts}]** {text_preview}")
            lines.append(f"  https://youtu.be/{params.video_id}?t={t}")
    else:
        lines.append("\n*자막 데이터 없음*")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# Tool 5: 시청 기록 타임라인
# ──────────────────────────────────────────────

class YtTimelineInput(BaseModel):
    """시청 타임라인 입력."""
    model_config = ConfigDict(extra="forbid")

    date: Optional[str] = Field(
        default=None,
        description="특정 날짜 (YYYY-MM-DD). 없으면 최근 7일.",
    )
    limit: int = Field(default=20, ge=1, le=50, description="최대 반환 수")


@mcp.tool(
    name="yt_history_timeline",
    annotations={
        "title": "시청 타임라인",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def yt_history_timeline(params: YtTimelineInput, ctx: Context) -> str:
    """특정 날짜 또는 최근 시청한 영상 목록을 시간순으로 보여줍니다.

    "그날 뭐 봤더라?" 형태의 질문에 활용합니다.

    Args:
        params (YtTimelineInput): 조회 조건
            - date (Optional[str]): 날짜 (YYYY-MM-DD)
            - limit (int): 최대 반환 수

    Returns:
        str: Markdown 형식의 시청 타임라인
    """
    state = _get_state(ctx)
    conn = _db_conn(state)

    if params.date:
        rows = conn.execute("""
            SELECT v.video_id, v.title, v.watched_at, v.duration, v.category,
                   c.name as channel_name
            FROM videos v
            LEFT JOIN channels c ON v.channel_id = c.channel_id
            WHERE v.watched_at LIKE ?
            ORDER BY v.watched_at DESC LIMIT ?
        """, (f"{params.date}%", params.limit)).fetchall()
        period = params.date
    else:
        rows = conn.execute("""
            SELECT v.video_id, v.title, v.watched_at, v.duration, v.category,
                   c.name as channel_name
            FROM videos v
            LEFT JOIN channels c ON v.channel_id = c.channel_id
            ORDER BY v.watched_at DESC LIMIT ?
        """, (params.limit,)).fetchall()
        period = "최근"

    conn.close()

    if not rows:
        return "해당 기간에 시청 기록이 없습니다."

    lines = [f"## 시청 타임라인 ({period})\n"]
    for row in rows:
        watched = row["watched_at"][:16] if row["watched_at"] else "N/A"
        duration = _format_duration(row["duration"])
        channel = row["channel_name"] or "알 수 없음"
        lines.append(
            f"- **{watched}** | [{row['title']}](https://www.youtube.com/watch?v={row['video_id']}) "
            f"— {channel} ({duration})"
        )

    return "\n".join(lines)


# ──────────────────────────────────────────────
# 엔트리포인트
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YouTube 시청 기록 검색 MCP 서버")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio",
                        help="전송 방식 (stdio: Claude Code, http: 원격)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP 포트 (--transport http 시)")
    parser.add_argument("--db", help=f"DB 경로 (기본: {DEFAULT_DB})")
    parser.add_argument("--index", help=f"인덱스 경로 (기본: {DEFAULT_INDEX})")
    args = parser.parse_args()

    # 환경변수로 경로 오버라이드
    if args.db:
        os.environ["YT_HISTORY_DB"] = args.db
    if args.index:
        os.environ["YT_HISTORY_INDEX"] = args.index

    if args.transport == "http":
        mcp.run(transport="streamable_http", port=args.port)
    else:
        mcp.run()  # stdio (기본)
