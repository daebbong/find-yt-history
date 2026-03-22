# yt-history-search

내가 본 YouTube 시청 기록을 다각도로 자연어 검색하는 로컬 도구.

## 검색 가능한 차원

| 차원 | 예시 쿼리 | 동작 방식 |
|------|----------|----------|
| **장면/내용** | "파스타 만드는 장면" | 자막 시맨틱 검색 |
| **채널** | "백종원 채널에서..." | 채널명 SQL 필터 |
| **카테고리** | "요리 영상", "테크 영상" | YouTube 카테고리 필터 |
| **시청 시점** | "지난달에 본", "올해" | 시청일 범위 필터 |
| **제목/태그** | "갤럭시 리뷰" | FTS5 키워드 검색 |
| **영상 길이** | "짧은 영상", "긴 영상" | duration 필터 |
| **복합** | "지난달 본 요리 채널에서 파스타" | 위 전부 조합 |

## 아키텍처

```
Google Takeout (watch-history.json)
        │
        ▼
   [ingest.py] ── yt-dlp로 메타데이터 + 자막 수집
        │
        ▼
   SQLite DB (videos, channels, subtitle_chunks, FTS 인덱스)
        │
        ▼
   [build_index.py] ── sentence-transformers 임베딩
        │
        ▼
   FAISS 인덱스 (자막 청크 벡터 + 영상 벡터)
        │
        ▼
   [search.py] ── 쿼리 분해 → 메타필터 + 시맨틱 + FTS 하이브리드 검색
```

## 설치

```bash
pip install yt-dlp sentence-transformers faiss-cpu numpy
```

GPU가 있으면 `faiss-gpu`로 교체 가능.

## 사용법

### 1단계: Google Takeout에서 시청 기록 다운로드

1. https://takeout.google.com 접속
2. "YouTube 및 YouTube Music" 선택 → "YouTube" 체크
3. "모든 YouTube 데이터 포함" → "시청 기록" 만 선택
4. JSON 형식 선택 → 내보내기
5. 다운받은 `watch-history.json`을 이 디렉토리에 복사

### 2단계: 데이터 수집 (메타데이터 + 자막)

```bash
# 전체 수집 (영상 수에 따라 수 시간 소요)
python ingest.py --takeout watch-history.json --db history.db

# 테스트: 최근 100개만
python ingest.py --takeout watch-history.json --db history.db --limit 100

# 요청 간격 조절 (기본 1초, rate limit 걸리면 늘리기)
python ingest.py --takeout watch-history.json --db history.db --sleep 2.0
```

**참고**: 삭제된 영상이나 비공개 영상은 자동 스킵됩니다.
이미 수집된 영상은 재실행 시 스킵되므로 중단 후 이어서 실행 가능합니다.

### 3단계: 임베딩 인덱스 빌드

```bash
python build_index.py --db history.db --index-dir ./index

# 고품질 모델 사용 (GPU 권장)
python build_index.py --db history.db --model intfloat/multilingual-e5-large
```

### 4단계: 검색

```bash
# 단일 쿼리
python search.py --query "지난달에 본 요리 채널에서 파스타 만드는 장면"

# 대화형 모드
python search.py

# LLM 쿼리 분해 사용 (내부 vLLM 서버 연결)
python search.py --use-llm --api-base http://localhost:8000/v1
```

## 검색 결과 예시

```
============================================================
#1  백종원의 쿠킹클래스 - 까르보나라
    채널: 백종원의 요리비책  |  카테고리: Howto & Style  |  시청일: 2025-02-20
    스코어: 1.823
    링크: https://www.youtube.com/watch?v=abc123
    ├─ [05:30] 면을 알덴테로 삶아주시고 팬에 올리브유를 둘러...
    │  https://youtu.be/abc123?t=330
    ├─ [08:15] 계란 노른자와 파르미지아노 치즈를 넣고...
    │  https://youtu.be/abc123?t=495
```

## 내부 LLM 서버 연동 (선택)

`--use-llm` 옵션을 사용하면 쿼리 분해를 LLM이 수행합니다.
OpenAI-compatible API (vLLM, FastChat 등)가 필요합니다.

```bash
# vLLM 서버가 localhost:8000에서 실행 중이라면
python search.py --use-llm --api-base http://localhost:8000/v1

# 개발망 내부 서버
python search.py --use-llm --api-base http://internal-llm.company.net/v1
```

LLM 없이도 규칙 기반 파서로 기본적인 다각도 검색이 가능합니다.

## 성능 참고

| 시청 기록 수 | 수집 시간 (예상) | 인덱스 빌드 | DB 크기 |
|-------------|----------------|------------|---------|
| 100개 | ~5분 | ~1분 | ~10MB |
| 1,000개 | ~30분 | ~5분 | ~100MB |
| 10,000개 | ~5시간 | ~30분 | ~1GB |

## MCP 서버로 Claude Code / Claude Desktop 연동

### 추가 설치

```bash
pip install "mcp[cli]"
```

### Claude Code 연동

**방법 1: 프로젝트별 설정** — 프로젝트 루트에 `.mcp.json` 생성:

```json
{
  "mcpServers": {
    "yt_history": {
      "command": "python",
      "args": ["/absolute/path/to/mcp_server.py"],
      "env": {
        "YT_HISTORY_DB": "/absolute/path/to/history.db",
        "YT_HISTORY_INDEX": "/absolute/path/to/index"
      }
    }
  }
}
```

**방법 2: 글로벌 설정** — `~/.claude/claude_code_config.json`에 위 `mcpServers` 블록 추가.

### Claude Desktop 연동

설정 파일 위치:
- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

동일한 `mcpServers` 형식으로 추가.

### HTTP 모드 (원격 접속)

개발망/내부 서버에서 실행하고 다른 머신에서 접속:

```bash
python mcp_server.py --transport http --port 8080
```

### MCP에서 사용 가능한 도구 (5개)

| 도구명 | 설명 | 예시 쿼리 |
|--------|------|----------|
| `yt_history_search` | 다각도 시맨틱 검색 (메인) | "요리 채널에서 파스타 만드는 장면" |
| `yt_history_stats` | 시청 통계/패턴 분석 | "이번 달 시청 통계 보여줘" |
| `yt_history_channels` | 시청한 채널 목록 | "내가 많이 본 채널 top 10" |
| `yt_history_video_detail` | 특정 영상 상세 조회 | "이 영상의 전체 자막 타임라인" |
| `yt_history_timeline` | 시청 타임라인 | "어제 뭐 봤더라?" |

### 사용 예시 (Claude Code에서)

```
사용자: 지난달에 본 테크 영상 중에서 AI 모델 비교하는 내용 찾아줘
Claude: (yt_history_search 호출)
        → 채널: Fireship, 카테고리: Science & Technology
        → "GPT-4o vs Claude 3.5 성능 비교" [12:30] 타임스탬프와 함께 결과 반환

사용자: 그 영상 자막 전체 보여줘  
Claude: (yt_history_video_detail 호출)
        → 전체 자막 타임라인 + 메타데이터 반환

사용자: 이번주에 뭐 봤지?
Claude: (yt_history_timeline 호출)
        → 시간순 시청 목록 반환
```

## 향후 확장

- [ ] CLIP 기반 프레임 검색 (시각 장면 검색)
- [ ] Web UI (Streamlit/Gradio)
- [ ] 증분 업데이트 (새 시청 기록만 추가)
- [ ] 채널 구독자 수/특성 자동 수집
- [ ] MCP 서버로 래핑 → Claude Code에서 직접 검색
