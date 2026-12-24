
/* Small on-device policy learner. Chess rules are provided by chess.js. */
import { Chess } from "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/+esm";

const GLYPH = {
  wk:"♔", wq:"♕", wr:"♖", wb:"♗", wn:"♘", wp:"♙",
  bk:"♚", bq:"♛", br:"♜", bb:"♝", bn:"♞", bp:"♟"
};

const $ = id => document.getElementById(id);
const FILES = "abcdefgh";
const DB_NAME = "chess-learner-mobile";
const STORE = "state";

let game = new Chess();
let engineColor = "b";
let selected = null;
let history = [];
let engineSamples = [];
let ranked = [];
let model;
let stats = { games: 0, samples: 0 };

function randn() {
  return (Math.random() * 2 - 1) * 0.06;
}

function makeModel() {
  return {
    w: new Float32Array(70 * 32).map(randn),
    b: new Float32Array(32),
    v: new Float32Array(32).map(randn),
    vb: 0
  };
}

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);

    req.onupgradeneeded = () => {
      req.result.createObjectStore(STORE);
    };

    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function load() {
  try {
    const db = await openDB();

    const val = await new Promise((res, rej) => {
      const r = db.transaction(STORE)
        .objectStore(STORE).get("main");

      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });

    if (val) {
      model = val.model;
      stats = val.stats || stats;
    }
  } catch (e) {
    console.warn("Storage unavailable", e);
  }

  if (!model) model = makeModel();

  updateStats();
}

async function save() {
  try {
    const db = await openDB();

    db.transaction(STORE, "readwrite")
      .objectStore(STORE)
      .put({ model, stats }, "main");
  } catch (e) {
    $("learning").textContent =
      "Could not save on this browser: " + e.message;
  }
}

function updateStats() {
  $("games").textContent = stats.games;
  $("samples").textContent = stats.samples;
}

function encode(board) {
  const x = new Float32Array(70);
  const map = board.board();
  let i = 0;

  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = map[r][f];

      x[i++] = p
        ? (p.color === "w" ? 1 : -1) *
          (p.type === "p" ? 1 :
           p.type === "n" ? 2 :
           p.type === "b" ? 3 :
           p.type === "r" ? 4 :
           p.type === "q" ? 5 : 6) / 6
        : 0;
    }
  }

  x[64] = board.turn() === "w" ? 1 : -1;

  const fen = board.fen().split(" ");

  x[65] = fen[2].includes("K") ? 1 : 0;
  x[66] = fen[2].includes("Q") ? 1 : 0;
  x[67] = fen[2].includes("k") ? 1 : 0;
  x[68] = fen[2].includes("q") ? 1 : 0;
  x[69] = Math.min(100, Number(fen[4])) / 100;

  return x;
}

function moveFeatures(move) {
  const from =
    FILES.indexOf(move.from[0]) +
    (Number(move.from[1]) - 1) * 8;

  const to =
    FILES.indexOf(move.to[0]) +
    (Number(move.to[1]) - 1) * 8;

  return {
    from,
    to,
    promo: move.promotion
      ? ({ q: 1, r: 2, b: 3, n: 4 })[move.promotion]
      : 0
  };
}

function score(x, m) {
  const f = moveFeatures(m);
  let s = 0;

  for (let h = 0; h < 32; h++) {
    let a = model.b[h];

    for (let i = 0; i < 70; i++) {
      a += model.w[i * 32 + h] * x[i];
    }

    a = Math.tanh(a);

    const idx = (f.from * 64 + f.to) % 70;

    s += a * (model.v[h] + model.w[idx * 32 + h] * 0.12);
  }

  return s / 4 + (f.promo ? f.promo * 0.08 : 0)
    + randn() * 0.025;
}

function chooseEngineMove() {
  const moves = game.moves({ verbose: true });

  if (!moves.length) return null;

  const x = encode(game);

  const scored = moves
    .map(m => ({ m, s: score(x, m) }))
    .sort((a, b) => b.s - a.s);

  const temp = 0.7;

  const ex = scored.map(o =>
    Math.exp((o.s - scored[0].s) / temp)
  );

  const sum = ex.reduce((a, b) => a + b, 0);
  const probs = ex.map(v => v / sum);

  let pick = Math.random();
  let idx = 0;

  while (
    idx < probs.length - 1 &&
    (pick -= probs[idx]) > 0
  ) idx++;

  ranked = scored.slice(0, 5).map(o => ({
    san: o.m.san,
    prob: probs[scored.indexOf(o)] || 0
  }));

  return {
    move: scored[idx].m,
    x,
    features: moveFeatures(scored[idx].m)
  };
}

function train(result) {
  if (!engineSamples.length) {
    stats.games++;
    save();
    updateStats();
    return;
  }

  const lr = 0.0008;

  for (const sample of engineSamples) {
    const f = sample.features;
    const x = sample.x;

    for (let h = 0; h < 32; h++) {
      let a = model.b[h];

      for (let i = 0; i < 70; i++) {
        a += model.w[i * 32 + h] * x[i];
      }

      const activation = Math.tanh(a);
      const grad = result * activation * 0.001;

      model.v[h] += lr * grad;

      model.w[((f.from * 64 + f.to) % 70) * 32 + h]
        += lr * grad * 0.15;

      model.b[h] += lr * result * 0.0001;
    }
  }

  stats.games++;
  stats.samples += engineSamples.length;

  save();

  $("learning").textContent =
    `Game recorded. Updated from ${engineSamples.length} engine decisions. ` +
    "This is a small experimental learning rule; improvement is not guaranteed.";

  engineSamples = [];
  updateStats();
}

function status() {
  if (!game.isGameOver()) {
    return game.isCheck() ? "Check" : "In progress";
  }

  if (game.isCheckmate()) return "Checkmate";
  if (game.isStalemate()) return "Stalemate";
  if (game.isThreefoldRepetition()) return "Threefold repetition";
  if (game.isInsufficientMaterial()) return "Insufficient material";

  return "Draw";
}

function render() {
  const board = game.board();
  const flipped = engineColor === "w";

  $("board").innerHTML = "";

  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const rr = flipped ? 7 - r : r;
      const ff = flipped ? 7 - f : f;

      const sq = FILES[ff] + (8 - rr);
      const p = board[rr][ff];

      const b = document.createElement("button");

      b.className = "square " +
        ((r + f) % 2 === 0 ? "light" : "dark");

      b.dataset.square = sq;
      b.textContent = p ? GLYPH[p.color + p.type] : "";

      if (selected === sq) b.classList.add("selected");

      if (selected) {
        const targets = game.moves({
          square: selected,
          verbose: true
        });

        if (targets.some(m => m.to === sq)) {
          b.classList.add(p ? "capture" : "target");
        }
      }

      if (f === 0) {
        const c = document.createElement("span");
        c.className = "coord";
        c.textContent = 8 - rr;
        b.append(c);
      }

      if (r === 7) {
        const c = document.createElement("span");
        c.className = "coord";
        c.style.left = "auto";
        c.style.right = "3px";
        c.style.top = "auto";
        c.style.bottom = "1px";
        c.textContent = FILES[ff];
        b.append(c);
      }

      b.onclick = () => tap(sq, p);

      $("board").append(b);
    }
  }

  $("turn").textContent = game.isGameOver()
    ? "Game finished"
    : (game.turn() === "w" ? "White" : "Black") + " to move";

  $("result").textContent = status();

  updateStats();
  renderRanking();
}

function renderRanking() {
  const ol = $("ranking");
  ol.innerHTML = "";

  if (!ranked.length) {
    ol.innerHTML = "<li>Waiting for the engine's next move.</li>";
    return;
  }

  for (const r of ranked) {
    const li = document.createElement("li");

    li.textContent =
      `${r.san} · ${(r.prob * 100).toFixed(1)}%`;

    ol.append(li);
  }
}

/* The result is from the engine's perspective:
   +1 = engine wins, -1 = engine loses, 0 = draw. */
function finishGame() {
  if (!game.isGameOver()) return;

  let result = 0;

  if (game.isCheckmate()) {
    result = game.turn() === engineColor ? -1 : 1;
  }

  train(result);
  render();
}

function engineMove() {
  if (game.isGameOver() || game.turn() !== engineColor) return;

  const pick = chooseEngineMove();

  if (!pick) return;

  engineSamples.push({
    x: Array.from(pick.x),
    features: pick.features
  });

  game.move(pick.move);
  selected = null;

  render();

  if (game.isGameOver()) finishGame();
}

function startGame() {
  const choice = $("engineColor").value;

  // Accept both short and descriptive dropdown values.
  engineColor =
    choice === "w" || choice === "white" ? "w" : "b";

  game = new Chess();
  history = [];
  engineSamples = [];
  ranked = [];
  selected = null;

  $("learning").textContent =
    "New game. Finish it to train the model.";

  render();

  if (engineColor === "w") engineMove();
}

function tap(sq, p) {
  if (game.isGameOver() || game.turn() === engineColor) return;

  if (selected) {
    const moves = game.moves({
      square: selected,
      verbose: true
    }).filter(m => m.to === sq);

    if (moves.length) {
      let move = moves[0];

      if (moves.length > 1) {
        const answer = (
          prompt("Promote to q, r, b or n?", "q") || "q"
        ).toLowerCase();

        move = moves.find(m => m.promotion === answer) || moves[0];
      }

      history.push({
        fen: game.fen(),
        samples: engineSamples.length
      });

      game.move(move);
      selected = null;

      render();

      if (game.isGameOver()) {
        finishGame();
      } else {
        engineMove();
      }

      return;
    }
  }

  if (p && p.color === game.turn()) {
    selected = sq;
  } else {
    selected = null;
  }

  render();
}

$("new").onclick = startGame;

$("undo").onclick = () => {
  if (!history.length) return;

  const previous = history.pop();

  game.load(previous.fen);
  engineSamples = engineSamples.slice(0, previous.samples);
  selected = null;
  ranked = [];

  render();

  $("learning").textContent =
    "Move undone. The unfinished game has not been trained.";
};

$("reset").onclick = async () => {
  if (!confirm(
    "Delete the learned model and all training statistics on this device?"
  )) return;

  model = makeModel();
  stats = { games: 0, samples: 0 };
  engineSamples = [];
  ranked = [];

  await save();

  startGame();

  $("learning").textContent =
    "Model reset to random weights.";
};

async function boot() {
  if (!window.Chess) {
    $("result").textContent =
      "Chess rules library failed to load. Connect to the internet and refresh.";
    return;
  }

  await load();

  startGame();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js")
      .catch(console.warn);
  }
}

boot();
