# Publish Director — Short-Drama Pipeline

## When to Use

You package the finished short-drama episode, metadata, subtitles, and regulatory/license compliance disclosures into `publish_log` (`schemas/artifacts/publish_log.schema.json`).

## Mandatory Compliance, Regulatory & Platform Gates

### 1. Model & Asset License Clearance
- **MiniMax H3 Community License Territory Gate**:
  - When any shot or keyframe in `asset_manifest` was produced with local MiniMax H3 / H3-Image open weights (`minimax_h3_local_video`, `minimax_h3_local_image`), commercial/public distribution excludes **European Union (EU), United Kingdom (UK), South Korea (KR), and United States (US)** territories unless covered by a separate commercial license from MiniMax.
- **YuE2-3B Music & Reference Plate Boundaries**:
  - `yue2_local_music` (`m-a-p/YuE2-3B`) carries **CC-BY-NC-4.0** terms — verify commercial music clearance or substitute CC0/licensed music before commercial monetization.
  - Raw plates from `pose_reference_catalog` (`RuiC-PoseAtlas` / face plates) are strictly local conditioning inputs and must **never** be exported as standalone deliverables or cover images.
  - Confirm every `reference_wav_path` used by `voxcpm2_local_tts` has documented voice/likeness authorization.

### 2. Mainland China Micro-Drama & AI Labeling Regulations (When Targeting CN Platforms)
- **NRTA Order No. 16 (`《微短剧发展管理办法》`, effective 2026-09-01)**:
  - Classify using the statutory **Category I / Category II / Category III (`一类 / 二类 / 三类`)** tiers by investment scale and subject matter (do not mix with legacy `重点/普通/其他` wording):
    - **Category I (`一类`)**: Large investment or special subjects (politics, military, diplomacy, national security, judiciary, public security, etc.) -> requires corporate `《广播电视节目制作经营许可证》`, pre-production filing, and `《微短剧发行许可证》`.
    - **Category II (`二类`)**: Moderate investment, general subjects -> provincial NRTA approval notice (`批准文件`).
    - **Category III (`三类`)**: Low-budget general AI/animated micro-dramas -> reviewed before broadcast and assigned a **program ID (`节目编号`)** by the broadcasting platform.
  - **Opening credits requirement (Art. 17 & 27)**: Display exact drama title + permit / approval / platform program ID on the opening frame. Cover title **must match** the actual episode title verbatim (Douyin red line).
  - **Mandatory per-episode AI prompt (Art. 34)** + **CAC `[2025] No. 2` AI Synthesis Labeling Measures**: Every AI-generated episode must carry both **explicit visual AI labeling** in a prominent position and **implicit container/manifest metadata** (`AI-generated` attribute, tool/provider, content ID), plus active AI declaration on platform upload.

### 3. Platform Distribution & Automation Boundaries
- **WeChat Mini-Program Short Drama (`微信小程序短剧` + `绿泡泡短剧` Joint IAA Promotion)**:
  - Supports full official server-side API automation (`/wxa/sec/vod/pullupload` or `singlefileupload` named `"剧目名 - 集数"` -> `auditdrama` -> `/wxadrama/developerpublishdrama` -> `/wxadrama/batchprocessdramapromotion`).
  - **Hard technical floor**: resolution `> 720p` and video bitrate `> 0.5 Mbps` (batch fails with `106017` below floor); requires enterprise `文娱-微短剧` category + ICP filing + official `playlet-plugin`. Note: WeChat Channels (`视频号`) native drama upload has no public API and remains manual.
- **Hongguo (`红果短剧` via `https://www.shortdramas.com/`)**:
  - No public upload API. Finished AI/animated dramas require an enterprise **Copyright Holder (`版权方`)** account, signed cooperation contract, filing ID, and copyright chain materials; manual submission after automated local QC package generation.
- **Douyin (`抖音`)**:
  - User Service Agreement §5.1 and Community Convention Art. 32 **explicitly prohibit** any unauthorized automation, Playwright/RPA form-filling, or cookie-based batch uploaders (even when a human clicks the final button). Automate **only pre-browser packaging** (spec/bitrate check, AI explicit/implicit labels, cover/title parity check, copy & hashtag candidates) and perform browser upload manually.

### 4. Technical vs. Creative Acceptance Boundary
- Record explicitly in `publish_log` that `media_diagnose`, `h3_scene_stitch`, and `ffprobe` certify signal integrity only; final dramatic, character-identity, and legal sign-off belongs to the human producer.
