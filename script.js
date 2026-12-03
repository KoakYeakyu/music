/* 멜론 2026 분위기 검색 - 브라우저에서 바로 동작 (서버/파이썬 불필요)
 *
 * 1) 곡 설명(description)을 글자 단위 TF-IDF 벡터로 만든다.
 * 2) 검색 문장도 같은 방식으로 벡터로 만들고(+분위기 사전으로 비슷한 말 보강) 코사인 유사도로 비교한다.
 * 3) 추천 목록은 다음 검색 전까지 고정. 👍/👎는 '평가'만 기록하고, 다음 검색부터 아래 식으로 반영한다.
 *      q' = ALPHA*q0(새 검색 문장) + BETA*mean(좋아요 곡) - GAMMA*mean(싫어요 곡)
 */

// ----------------------------- 설정 -----------------------------
const MIN_K = 1, MAX_K = 5;
const EXCLUDE_RATED = true;   // 이미 평가한 곡은 다음 검색 결과에서 제외
const MIN_SIM = 0;            // 설명 유사도가 이 값 이하인 곡은 후보에서 제외
const ALPHA = 1.0;            // 새 검색 문장 가중치
const BETA = 0.8;             // 좋아요 가중치
const GAMMA = 0.6;            // 싫어요 가중치
const EXPAND_WEIGHT = 0.6;    // 분위기 사전으로 보강한 단어의 가중치

// 분위기 사전: 검색 문장에 [패턴]이 있으면 곡 설명에 자주 나오는 비슷한 말을 덧붙인다.
const LEXICON = [
  [/비|우산|장마|흐린/, "쓸쓸한 감성 서정적인 애절한 아련한 잔잔한"],
  [/우울|슬픈|슬프|눈물|이별|헤어|울고|울적/, "이별 애절한 아픔 그리움 눈물 슬픈 감성"],
  [/신나|신난|활기|텐션|파티|흥|들뜨/, "신나는 경쾌한 에너지 중독성 유쾌한 파워풀한"],
  [/운동|헬스|러닝|달리|질주/, "강렬한 에너지 파워풀한 폭발적인 비트 힙합"],
  [/공부|집중|작업|독서|카페/, "잔잔한 어쿠스틱 서정적인 피아노 감미로운 따뜻한"],
  [/잠|새벽|밤|수면|잔잔|차분|힐링|편안|휴식/, "잔잔한 따뜻한 감미로운 몽환적인 어쿠스틱 서정적인 피아노"],
  [/드라이브|여행|바다|여름|휴가|시원|청량|해변/, "시원한 청량한 여름 경쾌한 서머"],
  [/겨울|눈|크리스마스|캐럴|연말/, "겨울 따뜻한 설렘 눈"],
  [/사랑|설레|설렘|썸|연애|고백|로맨|데이트/, "사랑 설렘 로맨틱한 달콤한 사랑스러운 감미로운"],
  [/위로|지친|지쳐|힘들|퇴근|피곤|번아웃|스트레스/, "지친 위로 따뜻한 희망찬 감성 마음"],
  [/응원|희망|용기|도전|벅차|파이팅|성장/, "희망찬 벅차오르는 웅장한 에너지"],
  [/청춘|학창|추억|그리|옛날|예전|향수/, "청춘 그리움 어린 추억 시대 스테디셀러"],
  [/록|락|밴드|기타|페스티벌/, "록 밴드 기타 강렬한 폭발적인"],
  [/힙합|랩/, "힙합 랩 비트 강렬한"],
  [/댄스|클럽|춤/, "댄스 비트 일렉트로닉 신스팝 경쾌한"],
  [/트로트|부모님|어르신|효도/, "트로트 국민 명곡"],
  [/웅장|감동|영화|ost|드라마|애니/, "OST 웅장한 감동 드라마 주제가"],
  [/설레는|봄|벚꽃|산뜻/, "설렘 달콤한 청량한 산뜻 사랑스러운"],
];

// ----------------------------- 벡터 만들기 -----------------------------
function tokenize(text) {
  const words = String(text).toLowerCase().match(/[가-힣a-z0-9]+/g) || [];
  const tokens = [];
  for (const w of words) {
    if (w.length >= 2) tokens.push("w:" + w);
    for (let i = 0; i < w.length - 1; i++) tokens.push("b:" + w.slice(i, i + 2));
  }
  return tokens;
}

function buildIndex(songs) {
  const docTokens = songs.map(s => tokenize(s.d || (s.a + " " + s.t)));
  const dfCount = new Map();
  for (const toks of docTokens) for (const t of new Set(toks)) dfCount.set(t, (dfCount.get(t) || 0) + 1);
  const N = songs.length;
  const idf = new Map();
  for (const [t, c] of dfCount) idf.set(t, Math.log((N + 1) / (c + 1)) + 1);

  const vecs = docTokens.map(toks => {
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    const v = new Map();
    for (const [t, c] of tf) v.set(t, (1 + Math.log(c)) * idf.get(t));
    return normalize(v);
  });
  return { idf, vecs };
}

function normalize(v) {
  let s = 0;
  for (const x of v.values()) s += x * x;
  s = Math.sqrt(s) || 1;
  for (const [k, x] of v) v.set(k, x / s);
  return v;
}

function dot(a, b) {
  if (a.size > b.size) [a, b] = [b, a];
  let s = 0;
  for (const [k, x] of a) { const y = b.get(k); if (y) s += x * y; }
  return s;
}

function addScaled(target, v, scale) {
  for (const [k, x] of v) target.set(k, (target.get(k) || 0) + x * scale);
}

function meanVec(indices, vecs) {
  const m = new Map();
  for (const i of indices) addScaled(m, vecs[i], 1 / indices.length);
  return m;
}

function embedQuery(text, idf) {
  const tf = new Map();
  const add = (tokens, w) => {
    for (const t of tokens) if (idf.has(t)) tf.set(t, (tf.get(t) || 0) + w);
  };
  add(tokenize(text), 1);
  const lower = text.toLowerCase();
  for (const [re, extra] of LEXICON) if (re.test(lower)) add(tokenize(extra), EXPAND_WEIGHT);
  const v = new Map();
  for (const [t, c] of tf) v.set(t, (1 + Math.log(c)) * idf.get(t));
  return normalize(v);
}

// ----------------------------- 추천 로직 -----------------------------
function newState() {
  return { liked: [], disliked: [], query: "", shown: [], shownSim: {}, shownScore: {} };
}

function recommend(query, k, genre, state, songs, index) {
  const q0 = embedQuery(query, index.idf);
  const q = new Map();
  addScaled(q, q0, ALPHA);
  if (state.liked.length) addScaled(q, meanVec(state.liked, index.vecs), BETA);
  if (state.disliked.length) addScaled(q, meanVec(state.disliked, index.vecs), -GAMMA);
  normalize(q);

  const rated = new Set([...state.liked, ...state.disliked]);
  const rows = [];
  for (let i = 0; i < songs.length; i++) {
    const base = dot(q0, index.vecs[i]);
    if (base <= MIN_SIM) continue;
    if (EXCLUDE_RATED && rated.has(i)) continue;
    if (genre && genre !== "전체" && songs[i].g !== genre) continue;
    rows.push({ i, base, score: dot(q, index.vecs[i]) });
  }
  rows.sort((a, b) => b.score - a.score || songs[a.i].r - songs[b.i].r);
  const top = rows.slice(0, k);

  state.query = query;
  state.shown = top.map(r => r.i);
  state.shownSim = {};
  state.shownScore = {};
  for (const r of top) { state.shownSim[r.i] = r.base; state.shownScore[r.i] = r.score; }
  return state;
}

function setRating(state, idx, kind) {
  // 같은 평가를 다시 누르면 취소, 다른 평가를 누르면 교체
  const wasLiked = state.liked.includes(idx);
  const wasDisliked = state.disliked.includes(idx);
  state.liked = state.liked.filter(i => i !== idx);
  state.disliked = state.disliked.filter(i => i !== idx);
  if (kind === "like" && !wasLiked) state.liked.push(idx);
  if (kind === "dislike" && !wasDisliked) state.disliked.push(idx);
}

// ----------------------------- 화면 -----------------------------
function initUI() {
  const index = buildIndex(SONGS);
  let state = newState();

  const $ = id => document.getElementById(id);
  const form = $("search-form"), queryEl = $("query"), countEl = $("count"), genreEl = $("genre");
  const area = $("results-area"), listEl = $("results"), notice = $("notice");

  // 장르 드롭다운
  const genres = ["전체", ...[...new Set(SONGS.map(s => s.g))].sort()];
  genreEl.innerHTML = genres.map(g => `<option>${g}</option>`).join("");

  // 예시 문장
  const examples = ["비 오는 날 퇴근길에 듣기 좋은 노래", "운동할 때 텐션 올려주는 신나는 노래", "새벽에 혼자 듣는 잔잔한 노래", "여름 드라이브 청량한 노래", "이별해서 펑펑 울고 싶을 때"];
  const exBox = $("examples");
  for (const text of examples) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.addEventListener("click", () => { queryEl.value = text; search(); });
    exBox.appendChild(b);
  }

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const titleOf = i => `${SONGS[i].t} - ${SONGS[i].a}`;

  function renderList() {
    listEl.innerHTML = state.shown.map((i, n) => {
      const s = SONGS[i];
      const liked = state.liked.includes(i), disliked = state.disliked.includes(i);
      return `<li class="song ${liked ? "liked" : ""} ${disliked ? "disliked" : ""}">
        <div class="num">${n + 1}</div>
        <div><span class="title">${esc(s.t)}</span><span class="artist">${esc(s.a)}</span></div>
        <div class="desc">${esc(s.d || "(설명 없음)")}</div>
        <div class="meta"><span class="tag">${esc(s.g)}${s.s === "pred" ? " (예측)" : ""}</span>멜론 ${s.r}위 · 설명 유사도 ${state.shownSim[i].toFixed(3)} · 추천 점수 ${state.shownScore[i].toFixed(3)}</div>
        <div class="rate">
          <button type="button" class="up" data-i="${i}" data-kind="like" aria-pressed="${liked}" aria-label="좋아요">👍</button>
          <button type="button" class="down" data-i="${i}" data-kind="dislike" aria-pressed="${disliked}" aria-label="싫어요">👎</button>
        </div>
      </li>`;
    }).join("");
  }

  function renderStatus() {
    $("last-query").textContent = state.query ? `마지막 검색 문장: ${state.query}` : "";
    $("like-count").textContent = state.liked.length;
    $("dislike-count").textContent = state.disliked.length;
    $("like-list").textContent = state.liked.map(i => SONGS[i].t).join(", ") || "없음";
    $("dislike-list").textContent = state.disliked.map(i => SONGS[i].t).join(", ") || "없음";
  }

  function search() {
    const query = queryEl.value.trim();
    if (!query) {
      queryEl.focus();
      showNotice("검색 문장을 입력해주세요. 위의 예시 문장을 눌러봐도 좋아요.");
      area.hidden = false;
      return;
    }
    const k = Math.min(Math.max(parseInt(countEl.value, 10) || 3, MIN_K), MAX_K);
    recommend(query, k, genreEl.value, state, SONGS, index);
    area.hidden = false;
    if (state.shown.length) hideNotice();
    else showNotice("조건에 맞는 곡이 없어요. 장르를 '전체'로 바꾸거나, 분위기나 상황을 더 풀어서 써보세요.");
    renderList();
    renderStatus();
  }

  function showNotice(msg) { notice.textContent = msg; notice.hidden = false; }
  function hideNotice() { notice.hidden = true; }

  form.addEventListener("submit", e => { e.preventDefault(); search(); });

  listEl.addEventListener("click", e => {
    const btn = e.target.closest("button[data-i]");
    if (!btn) return;
    setRating(state, parseInt(btn.dataset.i, 10), btn.dataset.kind);
    renderList();      // 목록 순서는 그대로, 평가 표시만 바뀜
    renderStatus();
  });

  $("reset").addEventListener("click", () => {
    state.liked = []; state.disliked = [];
    renderList();
    renderStatus();
    showNotice("누적 피드백을 모두 지웠어요.");
  });
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", initUI);
}
if (typeof module !== "undefined") {
  module.exports = { buildIndex, recommend, newState, setRating };
}
