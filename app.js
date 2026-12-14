/* ارسمها — لعبة الرسم والتخمين */
(function () {
  'use strict';

  /* ---------------------------------------------------------------- model */
  var SIZE = 28, PAD = 1.0;
  var M = null;

  function loadModel() {
    var meta = window.MODEL_META;
    var raw = atob(window.__MB || '');
    var off = 0;
    var layers = [];
    for (var i = 0; i < 3; i++) {
      var rows = meta.shapes[i][0], cols = meta.shapes[i][1], n = rows * cols;
      var s = meta.scales[i];
      var w = new Float32Array(n);
      for (var k = 0; k < n; k++) {
        var b = raw.charCodeAt(off + k);
        w[k] = (b > 127 ? b - 256 : b) * s;
      }
      off += n;
      var Wt = new Float32Array(n);
      for (var o = 0; o < cols; o++) {
        for (var j = 0; j < rows; j++) Wt[o * rows + j] = w[j * cols + o];
      }
      layers.push({ rows: rows, cols: cols, Wt: Wt, b: Float32Array.from(meta.biases[i]) });
    }
    M = { layers: layers, labels: meta.labels };
  }

  function forward(input) {
    var h = input;
    for (var L = 0; L < 3; L++) {
      var lay = M.layers[L], rows = lay.rows, cols = lay.cols, Wt = lay.Wt, b = lay.b;
      var out = new Float32Array(cols);
      for (var o = 0; o < cols; o++) {
        var acc = b[o], base = o * rows;
        for (var i = 0; i < rows; i++) acc += Wt[base + i] * h[i];
        out[o] = L < 2 ? (acc > 0 ? acc : 0) : acc;
      }
      h = out;
    }
    var mx = -1e30, i2;
    for (i2 = 0; i2 < h.length; i2++) if (h[i2] > mx) mx = h[i2];
    var sum = 0, p = new Float64Array(h.length);
    for (i2 = 0; i2 < h.length; i2++) { p[i2] = Math.exp(h[i2] - mx); sum += p[i2]; }
    for (i2 = 0; i2 < h.length; i2++) p[i2] /= sum;
    return p;
  }

  /* ------------------------------------------------------------ rasterizer */
  function splat(grid, px, py) {
    var offs = [[0, 0], [0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]];
    for (var oi = 0; oi < offs.length; oi++) {
      var x = px + offs[oi][0], y = py + offs[oi][1];
      var x0 = Math.floor(x), y0 = Math.floor(y);
      var fx = x - x0, fy = y - y0;
      var cxs = [0, 1, 0, 1], cys = [0, 0, 1, 1];
      var wts = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy];
      for (var c = 0; c < 4; c++) {
        var xi = x0 + cxs[c], yi = y0 + cys[c], wt = wts[c];
        if (wt === 0) continue;
        if (xi < 0 || xi >= SIZE || yi < 0 || yi >= SIZE) continue;
        grid[yi * SIZE + xi] += wt;
      }
    }
  }

  function rasterize(strokes, angle) {
    var pts = [], s, i;
    for (s = 0; s < strokes.length; s++) {
      if (strokes[s] && strokes[s].length) pts.push(strokes[s]);
    }
    if (!pts.length) return null;
    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    var sumX = 0, sumY = 0, cnt = 0;
    for (s = 0; s < pts.length; s++) {
      for (i = 0; i < pts[s].length; i++) {
        var q = pts[s][i];
        if (q.x < minX) minX = q.x; if (q.x > maxX) maxX = q.x;
        if (q.y < minY) minY = q.y; if (q.y > maxY) maxY = q.y;
        sumX += q.x; sumY += q.y; cnt++;
      }
    }
    var work = pts;
    if (angle) {
      var cx0 = sumX / cnt, cy0 = sumY / cnt;
      var ca = Math.cos(angle), sa = Math.sin(angle);
      work = pts.map(function (st) {
        return st.map(function (p) {
          var dx = p.x - cx0, dy = p.y - cy0;
          return { x: cx0 + dx * ca - dy * sa, y: cy0 + dx * sa + dy * ca };
        });
      });
      minX = Infinity; minY = Infinity; maxX = -Infinity; maxY = -Infinity;
      for (s = 0; s < work.length; s++) {
        for (i = 0; i < work[s].length; i++) {
          var q2 = work[s][i];
          if (q2.x < minX) minX = q2.x; if (q2.x > maxX) maxX = q2.x;
          if (q2.y < minY) minY = q2.y; if (q2.y > maxY) maxY = q2.y;
        }
      }
    }
    var w = maxX - minX, h = maxY - minY;
    var mx = Math.max(w, h);
    if (mx < 1e-6) mx = 1;
    var sc = (SIZE - 2 * PAD) / mx;
    var ox = (SIZE - w * sc) / 2, oy = (SIZE - h * sc) / 2;
    var grid = new Float64Array(SIZE * SIZE);
    for (s = 0; s < work.length; s++) {
      var st2 = work[s];
      var px = new Float64Array(st2.length), py = new Float64Array(st2.length);
      for (i = 0; i < st2.length; i++) {
        px[i] = (st2[i].x - minX) * sc + ox;
        py[i] = (st2[i].y - minY) * sc + oy;
      }
      if (st2.length === 1) { splat(grid, px[0], py[0]); continue; }
      for (i = 0; i < st2.length - 1; i++) {
        var d = Math.hypot(px[i + 1] - px[i], py[i + 1] - py[i]);
        var n = Math.max(2, Math.ceil(d / 0.45) + 1);
        for (var k = 0; k < n; k++) {
          var t = k / (n - 1);
          splat(grid, px[i] + (px[i + 1] - px[i]) * t, py[i] + (py[i + 1] - py[i]) * t);
        }
      }
    }
    // 3x3 blur [1,2,1]x[1,2,1]/16 with edge padding
    var g2 = new Float64Array(SIZE * SIZE);
    var idx = function (x, y) {
      x = x < 0 ? 0 : (x > SIZE - 1 ? SIZE - 1 : x);
      y = y < 0 ? 0 : (y > SIZE - 1 ? SIZE - 1 : y);
      return y * SIZE + x;
    };
    for (var yy = 0; yy < SIZE; yy++) {
      for (var xx = 0; xx < SIZE; xx++) {
        var v = 0;
        v += grid[idx(xx - 1, yy - 1)] + 2 * grid[idx(xx, yy - 1)] + grid[idx(xx + 1, yy - 1)];
        v += 2 * (grid[idx(xx - 1, yy)] + 2 * grid[idx(xx, yy)] + grid[idx(xx + 1, yy)]);
        v += grid[idx(xx - 1, yy + 1)] + 2 * grid[idx(xx, yy + 1)] + grid[idx(xx + 1, yy + 1)];
        g2[yy * SIZE + xx] = v / 16;
      }
    }
    var mxv = 0;
    for (i = 0; i < g2.length; i++) if (g2[i] > mxv) mxv = g2[i];
    if (mxv > 1e-6) for (i = 0; i < g2.length; i++) g2[i] /= mxv;
    return g2;
  }

  function predict(strokes) {
    if (!M) return null;
    var angles = [0, 0.12, -0.12];
    var acc = null, used = 0;
    for (var a = 0; a < angles.length; a++) {
      var g = rasterize(strokes, angles[a]);
      if (!g) continue;
      var p = forward(g);
      if (!acc) acc = new Float64Array(p.length);
      for (var i = 0; i < p.length; i++) acc[i] += p[i];
      used++;
    }
    if (!acc || !used) return null;
    var order = [];
    for (var j = 0; j < acc.length; j++) order.push(j);
    order.sort(function (x, y) { return acc[y] - acc[x]; });
    var res = [];
    for (var k = 0; k < 3; k++) res.push({ i: order[k], p: acc[order[k]] / used });
    return res;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { loadModel: loadModel, predict: predict, rasterize: rasterize, forward: forward, getModel: function () { return M; } };
  }
  if (typeof document === 'undefined') return;

  /* ------------------------------------------------------------------ game */
  var AR = ['قطة', 'كلب', 'بيت', 'شجرة', 'شمس', 'قمر', 'نجمة', 'سمكة', 'عربية', 'وردة',
    'تفاحة', 'موزة', 'كتاب', 'ساعة', 'مفتاح', 'شمسية', 'مركب', 'طيارة', 'سحابة', 'جبل',
    'كوب', 'قلم', 'عين', 'طير', 'تاج', 'عجلة', 'باب', 'شمعة', 'نظارة', 'بيتزا'];
  var CATS = ['cat', 'dog', 'house', 'tree', 'sun', 'moon', 'star', 'fish', 'car', 'flower',
    'apple', 'banana', 'book', 'clock', 'key', 'umbrella', 'sailboat', 'airplane', 'cloud', 'mountain',
    'cup', 'pencil', 'eye', 'bird', 'crown', 'bicycle', 'door', 'candle', 'eyeglasses', 'pizza'];

  var ROUND_SECONDS = 60;
  var ROUNDS = 5;
  var CFG = { winP: 0.30, nearP: 0.16 };

  var S = {
    mode: 'solo',
    screen: 'home',
    score: 0,
    round: 0,
    wins: 0,
    target: -1,
    targetWord: '',
    strokes: [],
    drawing: false,
    running: false,
    timeLeft: ROUND_SECONDS,
    startAt: 0,
    guess: null,
    room: null
  };

  var $ = function (id) { return document.getElementById(id); };
  var el = {
    scorePill: $('scorePill'), scoreVal: $('scoreVal'), btnHome: $('btnHome'),
    targetWord: $('targetWord'), timerVal: $('timerVal'), timerBox: $('timerBox'),
    timerFill: $('timerFill'), guessBar: $('guessBar'), guessText: $('guessText'),
    guessPct: $('guessPct'), liveDot: $('liveDot'), pad: $('pad'), padHint: $('padHint'),
    overlay: $('overlay'), sheet: $('sheet'), toast: $('toast'), roomStatus: $('roomStatus'),
    lobbyMsg: $('lobbyMsg'), codeInput: $('codeInput'), codeBig: $('codeBig'),
    waitTitle: $('waitTitle'), waitSub: $('waitSub')
  };

  function show(name) {
    S.screen = name;
    var screens = document.querySelectorAll('.screen');
    for (var i = 0; i < screens.length; i++) screens[i].classList.toggle('active', screens[i].id === 'screen-' + name);
    el.btnHome.hidden = (name === 'home');
    document.querySelector('.topbar .brand').style.visibility = (name === 'home') ? 'hidden' : 'visible';
    el.scorePill.hidden = (name === 'home' || name === 'wait' || name === 'lobby' || (S.mode === 'room' && name === 'play'));
    if (name === 'play') resizePad();
  }

  function toast(msg, ms) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(function () { el.toast.hidden = true; }, ms || 1800);
  }

  function vibrate(p) { if (navigator.vibrate) { try { navigator.vibrate(p); } catch (e) {} } }

  function openSheet(html) {
    el.sheet.innerHTML = html;
    el.overlay.hidden = false;
  }
  function closeSheet() { el.overlay.hidden = true; el.sheet.innerHTML = ''; }

  /* ------------------------------------------------------------- drawing */
  var ctx = null, dpr = 1;

  function resizePad() {
    var c = el.pad, wrap = c.parentElement;
    var w = wrap.clientWidth, h = wrap.clientHeight;
    if (!w || !h) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    var oldW = c.width / dpr, oldH = c.height / dpr;
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
    c.style.width = w + 'px';
    c.style.height = h + 'px';
    ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#1B2430';
    ctx.lineWidth = 5;
    if (oldW > 0 && oldH > 0 && (oldW !== w || oldH !== h)) {
      var sx = w / oldW, sy = h / oldH;
      for (var s = 0; s < S.strokes.length; s++)
        for (var i = 0; i < S.strokes[s].length; i++) {
          S.strokes[s][i].x *= sx; S.strokes[s][i].y *= sy;
        }
    }
    redraw();
  }

  function redraw() {
    if (!ctx) return;
    var c = el.pad;
    ctx.clearRect(0, 0, c.width / dpr, c.height / dpr);
    ctx.beginPath();
    for (var s = 0; s < S.strokes.length; s++) {
      var st = S.strokes[s];
      if (!st.length) continue;
      ctx.moveTo(st[0].x, st[0].y);
      if (st.length === 1) ctx.lineTo(st[0].x + 0.1, st[0].y);
      for (var i = 1; i < st.length; i++) ctx.lineTo(st[i].x, st[i].y);
    }
    ctx.stroke();
    el.padHint.classList.toggle('hide', S.strokes.length > 0);
  }

  function padPoint(e) {
    var r = el.pad.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  function bindPad() {
    var c = el.pad;
    c.addEventListener('pointerdown', function (e) {
      if (!S.running) return;
      e.preventDefault();
      S.drawing = true;
      S.strokes.push([padPoint(e)]);
      try { c.setPointerCapture(e.pointerId); } catch (err) {}
      redraw();
    });
    c.addEventListener('pointermove', function (e) {
      if (!S.drawing || !S.running) return;
      e.preventDefault();
      var p = padPoint(e);
      var st = S.strokes[S.strokes.length - 1];
      var last = st[st.length - 1];
      if (Math.hypot(p.x - last.x, p.y - last.y) < 1.6) return;
      st.push(p);
      // incremental draw of the last segment
      ctx.beginPath();
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      el.padHint.classList.add('hide');
    });
    var end = function (e) {
      if (!S.drawing) return;
      S.drawing = false;
      try { c.releasePointerCapture(e.pointerId); } catch (err) {}
      if (S.running && S.strokes.length) {
        var t = predict(S.strokes);
        if (t) { setGuess(t); checkWin(t); }
      }
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', end);
    window.addEventListener('resize', function () { if (S.screen === 'play') resizePad(); });
  }

  /* ---------------------------------------------------------- guess loop */
  var guessTimer = null;

  function guessTick() {
    if (!S.running) return;
    if (!S.strokes.length) { setGuess(null); return; }
    var top = predict(S.strokes);
    if (!top) return;
    setGuess(top);
    checkWin(top);
  }

  function checkWin(top) {
    if (S.target < 0 || !top || !top.length) return;
    var best = top[0], second = top[1] || { p: 0 };
    if (best.i === S.target) S.hitTicks = (S.hitTicks || 0) + 1;
    else S.hitTicks = 0;
    if (best.i !== S.target) return;
    var win = best.p >= CFG.winP ||
      (best.p >= CFG.winP * 0.45 && S.hitTicks >= 2) ||
      (best.p >= CFG.winP * 0.6 && best.p >= 1.6 * second.p);
    if (win) winRound(best.p);
  }

  function setGuess(top) {
    S.guess = top;
    if (!top) {
      el.guessBar.className = 'guess-bar think';
      el.guessText.textContent = 'ارسم أي حاجة…';
      el.guessPct.textContent = '';
      return;
    }
    var word = AR[top[0].i];
    var pct = Math.round(top[0].p * 100);
    var isTarget = top[0].i === S.target;
    var near = !isTarget && top.some(function (g) { return g.i === S.target && g.p >= CFG.nearP; });
    el.guessBar.className = 'guess-bar' + (near ? ' near' : '');
    el.guessText.textContent = near ? ('قربت… شايف ' + word) : ('شايف: ' + word);
    el.guessPct.textContent = pct + '%';
  }

  /* ------------------------------------------------------------ solo play */
  function pickWord() {
    var i = Math.floor(Math.random() * AR.length);
    if (i === S.target) i = (i + 1 + Math.floor(Math.random() * (AR.length - 1))) % AR.length;
    return i;
  }

  function startSession() {
    S.mode = 'solo';
    S.score = 0; S.round = 0; S.wins = 0; S.target = -1;
    el.scoreVal.textContent = '0';
    show('play');
    nextRound();
  }

  function nextRound() {
    if (S.mode === 'solo' && S.round >= ROUNDS) { endSession(); return; }
    S.round++;
    S.target = pickWord();
    S.targetWord = AR[S.target];
    S.strokes = [];
    S.running = true;
    S.hitTicks = 0;
    S.timeLeft = ROUND_SECONDS;
    S.startAt = performance.now();
    el.targetWord.textContent = S.targetWord;
    document.querySelector('.word-lbl').textContent = 'الجولة ' + S.round + '/' + ROUNDS + ' • ارسم';
    el.timerVal.textContent = String(ROUND_SECONDS);
    el.timerBox.classList.remove('low');
    el.timerFill.style.width = '100%';
    el.timerFill.classList.remove('low');
    el.guessBar.className = 'guess-bar think';
    el.guessText.textContent = 'ارسم أي حاجة…';
    el.guessPct.textContent = '';
    el.roomStatus.hidden = (S.mode !== 'room');
    el.roomStatus.textContent = S.mode === 'room' ? ('الجولة ' + S.round + ' • نفس الكلمة ليكم الاتنين') : '';
    show('play');
    redraw();
    if (!guessTimer) guessTimer = setInterval(guessTick, 200);
  }

  var rafId = null, lastT = 0;
  function loop(t) {
    rafId = requestAnimationFrame(loop);
    if (!S.running) return;
    if (!lastT) lastT = t;
    var dt = (t - lastT) / 1000;
    lastT = t;
    if (dt > 0.5) dt = 0.5;
    S.timeLeft -= dt;
    if (S.timeLeft <= 0) {
      S.timeLeft = 0;
      timeUp();
    }
    el.timerVal.textContent = String(Math.ceil(S.timeLeft));
    var frac = Math.max(0, S.timeLeft / ROUND_SECONDS);
    el.timerFill.style.width = (frac * 100) + '%';
    var low = S.timeLeft <= 10;
    el.timerBox.classList.toggle('low', low);
    el.timerFill.classList.toggle('low', low);
  }
  requestAnimationFrame(loop);

  function pointsFor(secondsLeft) {
    return 100 + Math.round(secondsLeft * 8);
  }

  function winRound(conf) {
    if (!S.running) return;
    S.running = false;
    S.drawing = false;
    var left = Math.max(0, S.timeLeft);
    var pts = pointsFor(left);
    vibrate([18, 40, 18]);
    el.guessBar.className = 'guess-bar hit';
    el.guessText.textContent = 'صح! ' + S.targetWord;
    el.guessPct.textContent = Math.round(conf * 100) + '%';
    if (S.mode === 'room') { roomWin(left); return; }
    S.score += pts;
    S.wins++;
    el.scoreVal.textContent = String(S.score);
    el.scorePill.classList.add('bump');
    setTimeout(function () { el.scorePill.classList.remove('bump'); }, 450);
    toast('+' + pts + ' نقطة');
    var last = S.round >= ROUNDS;
    openSheet(
      '<h3>صح! 🎉</h3>' +
      '<p>التطبيق عرف إنك بترسم <strong>' + S.targetWord + '</strong></p>' +
      '<div class="big-num">+' + pts + '</div>' +
      '<div class="sub-num">' + Math.round(left) + ' ثانية فاضلة • مجموعك ' + S.score + '</div>' +
      '<div class="actions">' +
      (last ? '<button class="btn primary big" id="ovEnd">شوف النتيجة</button>'
        : '<button class="btn primary big" id="ovNext">كلمة تانية</button>') +
      '</div>');
    $('ovNext') && $('ovNext').addEventListener('click', function () { closeSheet(); nextRound(); });
    $('ovEnd') && $('ovEnd').addEventListener('click', function () { closeSheet(); endSession(); });
  }

  function timeUp() {
    if (!S.running) return;
    S.running = false;
    S.drawing = false;
    if (S.mode === 'room') { roomTimeUp(); return; }
    openSheet(
      '<h3>خلص الوقت</h3>' +
      '<p>الكلمة كانت</p>' +
      '<div class="word-reveal">' + S.targetWord + '</div>' +
      '<div class="actions">' +
      (S.round >= ROUNDS ? '<button class="btn primary big" id="ovEnd">شوف النتيجة</button>'
        : '<button class="btn primary big" id="ovNext">كلمة تانية</button>') +
      '</div>');
    $('ovNext') && $('ovNext').addEventListener('click', function () { closeSheet(); nextRound(); });
    $('ovEnd') && $('ovEnd').addEventListener('click', function () { closeSheet(); endSession(); });
  }

  function endSession() {
    S.running = false;
    var msg = S.wins >= 4 ? 'وحش! 🔥' : S.wins >= 2 ? 'لعب حلو 👏' : 'جرّب تاني 💪';
    openSheet(
      '<h3>' + msg + '</h3>' +
      '<p>خلصت ' + ROUNDS + ' كلمات</p>' +
      '<div class="big-num">' + S.score + '</div>' +
      '<div class="sub-num">' + S.wins + ' من ' + ROUNDS + ' عرفتهم</div>' +
      '<div class="actions">' +
      '<button class="btn primary big" id="ovAgain">العب تاني</button>' +
      '<button class="btn" id="ovShare">شارك النتيجة</button>' +
      '<button class="btn ghost" id="ovHome">الرئيسية</button>' +
      '</div>');
    $('ovAgain').addEventListener('click', function () { closeSheet(); startSession(); });
    $('ovShare').addEventListener('click', function () {
      shareText('لعبت «ارسمها» وجبت ' + S.score + ' نقطة — ' + S.wins + ' من ' + ROUNDS + ' كلمات. جرب تغلبني: ' + location.href);
    });
    $('ovHome').addEventListener('click', function () { closeSheet(); goHome(); });
  }

  function shareText(text) {
    if (navigator.share) {
      navigator.share({ text: text }).catch(function () {});
      return;
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { toast('اتنسخ'); },
        function () { toast('مش عارف أنسخ، خد اللينك من فوق'); });
      return;
    }
    toast('مش عارف أنسخ على المتصفح ده');
  }

  function goHome() {
    S.running = false;
    document.querySelector('.word-lbl').textContent = 'ارسم';
    leaveRoom(true);
    closeSheet();
    show('home');
  }

  /* ---------------------------------------------------------------- rooms */
  var ROOM_HOST = 'https://ntfy.sh';
  var ROOM_PREFIX = 'ersemha-g1-';

  function roomCode() {
    var A = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789', s = '';
    var buf = new Uint8Array(4);
    (window.crypto || window.msCrypto).getRandomValues(buf);
    for (var i = 0; i < 4; i++) s += A[buf[i] % A.length];
    return s;
  }

  function roomTopic(code) { return ROOM_PREFIX + code.toLowerCase(); }

  function roomSend(msg) {
    var r = S.room;
    if (!r) return Promise.resolve();
    msg.from = r.pid;
    msg.at = Date.now();
    return fetch(ROOM_HOST + '/' + r.topic, {
      method: 'POST',
      body: JSON.stringify(msg),
      headers: { 'Content-Type': 'text/plain' }
    }).catch(function () {});
  }

  function roomOpen(code, role) {
    S.room = {
      code: code, topic: roomTopic(code), role: role,
      pid: Math.random().toString(36).slice(2, 10),
      round: 0, theirWin: null, myWin: null, started: false, es: null, wins: { me: 0, them: 0 }
    };
    var r = S.room;
    var es = new EventSource(ROOM_HOST + '/' + r.topic + '/sse');
    r.es = es;
    es.onmessage = function (ev) {
      var d;
      try { d = JSON.parse(ev.data); } catch (e) { return; }
      if (!d || d.event !== 'message' || !d.message) return;
      var m;
      try { m = JSON.parse(d.message); } catch (e) { return; }
      if (!m || m.from === S.room.pid) return;
      roomMessage(m);
    };
    es.onerror = function () { /* browser retries on its own */ };
  }

  function roomMessage(m) {
    var r = S.room;
    if (!r) return;
    if (m.t === 'hello') {
      roomSend({ t: 'hi' });
      if (r.role === 'host' && !r.started) startRoomRound();
      return;
    }
    if (m.t === 'hi') {
      if (r.role === 'host' && !r.started) startRoomRound();
      return;
    }
    if (m.t === 'round') {
      r.started = true;
      r.round = m.n;
      S.round = m.n;
      S.target = m.w;
      S.targetWord = AR[m.w];
      S.room.theirWin = null; S.room.myWin = null;
      startRoomPlay();
      return;
    }
    if (m.t === 'win') {
      r.theirWin = { n: m.n, ms: m.ms };
      if (r.myWin && r.myWin.n === m.n) resolveRoomRound();
      else if (!r.myWin && S.round === m.n) {
        r.wins.them++;
        S.running = false;
        openSheet('<h3>صاحبك كسب الجولة</h3><p>كان أسرع منك بـ ' + Math.round(m.ms / 100) / 10 + ' ثانية</p>' +
          '<div class="actions"><button class="btn primary big" id="ovRoomNext">الجولة اللي بعدها</button>' +
          '<button class="btn ghost" id="ovRoomOut">اطلع</button></div>');
        $('ovRoomNext').addEventListener('click', function () { closeSheet(); requestNextRound(); });
        $('ovRoomOut').addEventListener('click', function () { closeSheet(); goHome(); });
      }
      return;
    }
    if (m.t === 'next') {
      if (r.role === 'host') startRoomRound();
      return;
    }
    if (m.t === 'bye') {
      toast('صاحبك خرج من الغرفة');
      return;
    }
  }

  function startRoomRound() {
    var r = S.room;
    if (!r) return;
    r.round++;
    r.started = true;
    r.theirWin = null; r.myWin = null;
    var w = pickWord();
    roomSend({ t: 'round', n: r.round, w: w });
    S.round = r.round;
    S.target = w;
    S.targetWord = AR[w];
    startRoomPlay();
  }

  function startRoomPlay() {
    S.mode = 'room';
    S.strokes = [];
    S.running = true;
    S.hitTicks = 0;
    S.timeLeft = ROUND_SECONDS;
    S.startAt = performance.now();
    el.targetWord.textContent = S.targetWord;
    el.timerVal.textContent = String(ROUND_SECONDS);
    el.timerFill.style.width = '100%';
    el.guessBar.className = 'guess-bar think';
    el.guessText.textContent = 'ارسم أي حاجة…';
    el.guessPct.textContent = '';
    el.roomStatus.hidden = false;
    var rw = S.room && S.room.wins ? S.room.wins : { me: 0, them: 0 };
    el.roomStatus.textContent = 'الجولة ' + S.round + ' • انت ' + rw.me + ' - ' + rw.them + ' صاحبك';
    el.scorePill.hidden = true;
    show('play');
    redraw();
    if (!guessTimer) guessTimer = setInterval(guessTick, 200);
  }

  function roomWin(left) {
    var r = S.room;
    if (!r) return;
    var ms = Math.round((performance.now() - S.startAt));
    r.myWin = { n: S.round, ms: ms };
    roomSend({ t: 'win', n: S.round, ms: ms });
    if (r.theirWin && r.theirWin.n === S.round) { resolveRoomRound(); return; }
    openSheet('<h3>صح! 🎉</h3><p>التطبيق عرف <strong>' + S.targetWord + '</strong> — مستنيين نشوف صاحبك</p>' +
      '<div class="sub-num">' + (Math.round(ms / 100) / 10) + ' ثانية</div>');
    setTimeout(function () {
      if (!S.room || !S.room.myWin) return;
      if (S.room.theirWin && S.room.theirWin.n === S.round) resolveRoomRound();
      else roomResult(true);
    }, 1600);
  }

  function roomTimeUp() {
    openSheet('<h3>خلص الوقت</h3><p>الكلمة كانت</p><div class="word-reveal">' + S.targetWord + '</div>' +
      '<div class="actions"><button class="btn primary big" id="ovRoomNext">الجولة اللي بعدها</button>' +
      '<button class="btn ghost" id="ovRoomOut">اطلع</button></div>');
    $('ovRoomNext').addEventListener('click', function () { closeSheet(); requestNextRound(); });
    $('ovRoomOut').addEventListener('click', function () { closeSheet(); goHome(); });
  }

  function resolveRoomRound() {
    var r = S.room;
    if (!r || !r.myWin || !r.theirWin) return;
    var meWon = r.myWin.ms <= r.theirWin.ms;
    if (meWon) r.wins.me++; else r.wins.them++;
    roomResult(meWon);
  }

  function roomResult(meWon) {
    var r = S.room;
    openSheet('<h3>' + (meWon ? 'كسبت الجولة! 🏆' : 'صاحبك كسب الجولة') + '</h3>' +
      '<p>' + (meWon ? 'كنت أسرع' : 'جرّب تلحقه الجولة الجاية') + '</p>' +
      '<div class="actions"><button class="btn primary big" id="ovRoomNext">الجولة اللي بعدها</button>' +
      '<button class="btn ghost" id="ovRoomOut">اطلع</button></div>');
    $('ovRoomNext').addEventListener('click', function () { closeSheet(); requestNextRound(); });
    $('ovRoomOut').addEventListener('click', function () { closeSheet(); goHome(); });
  }

  function requestNextRound() {
    var r = S.room;
    if (!r) return;
    if (r.role === 'host') startRoomRound();
    else {
      roomSend({ t: 'next' });
      openSheet('<h3>مستني صاحبك</h3><p>لما يبدأ الجولة، هتبدأ عندك لوحدها.</p>' +
        '<div class="actions"><button class="btn ghost" id="ovRoomOut">اطلع</button></div>');
      $('ovRoomOut').addEventListener('click', function () { closeSheet(); goHome(); });
    }
  }

  function leaveRoom(silent) {
    var r = S.room;
    if (!r) return;
    if (!silent) roomSend({ t: 'bye' });
    if (r.es) { try { r.es.close(); } catch (e) {} }
    S.room = null;
  }

  /* --------------------------------------------------------------- wiring */
  function bindUi() {
    $('btnSolo').addEventListener('click', function () { startSession(); });
    $('btnRoom').addEventListener('click', function () { el.lobbyMsg.textContent = ''; show('lobby'); });
    $('btnHow').addEventListener('click', function () {
      openSheet('<h3>إزاي تلعب</h3>' +
        '<ul>' +
        '<li>هتلاقي كلمة فوق، زي <strong>قطة</strong>. ارسمها بإيدك على الشاشة.</li>' +
        '<li>التطبيق بيخمّن وإنت بترسم. أول ما يخمّن صح، الجولة تخلص.</li>' +
        '<li>كل ما تخلص أسرع، نقط أكتر. عندك ٦٠ ثانية للكلمة.</li>' +
        '<li>مع صاحبك: نفس الكلمة للاتنين، واللي التطبيق يخمّن رسمته الأول يكسب.</li>' +
        '</ul>' +
        '<div class="actions"><button class="btn primary" id="ovOk">تمام</button></div>');
      $('ovOk').addEventListener('click', closeSheet);
    });
    $('btnHome').addEventListener('click', goHome);
    $('btnUndo').addEventListener('click', function () {
      if (!S.running) return;
      S.strokes.pop();
      redraw();
    });
    $('btnClear').addEventListener('click', function () {
      if (!S.running) return;
      S.strokes = [];
      redraw();
      setGuess(null);
    });
    $('btnDone').addEventListener('click', function () {
      if (!S.running) return;
      if (!S.strokes.length) { toast('ارسم الأول'); return; }
      var top = predict(S.strokes);
      if (!top) return;
      var t1 = top[0], t2 = top[1] || { i: -1, p: 0 };
      if (t1.i === S.target && t1.p >= 0.10) { winRound(t1.p); return; }
      if (t2.i === S.target && t2.p >= 0.26 && (t1.p - t2.p) <= 0.14) { winRound(t2.p); return; }
      if (top.some(function (g) { return g.i === S.target; })) { toast('قربت… كمّل شوية'); return; }
      toast('لسه مش شايفها، كمّل');
    });
    $('btnSkip').addEventListener('click', function () {
      if (!S.running) return;
      if (S.mode === 'room') { S.running = false; requestNextRound(); return; }
      S.running = false;
      nextRound();
    });
    $('btnCreate').addEventListener('click', function () {
      var code = roomCode();
      el.codeBig.textContent = code;
      el.waitTitle.textContent = 'ابعت الكود لصاحبك';
      el.waitSub.textContent = 'لما يدخل، الجولة هتبدأ لوحدها.';
      show('wait');
      roomOpen(code, 'host');
      roomSend({ t: 'hello' });
    });
    $('btnJoin').addEventListener('click', function () {
      var code = (el.codeInput.value || '').trim().toUpperCase();
      if (code.length !== 4) { el.lobbyMsg.textContent = 'الكود ٤ حروف'; return; }
      el.lobbyMsg.textContent = '';
      el.codeBig.textContent = code;
      el.waitTitle.textContent = 'مستني صاحبك يبدأ';
      el.waitSub.textContent = 'لو الكود صح، الجولة هتبدأ لوحدها.';
      show('wait');
      roomOpen(code, 'guest');
      roomSend({ t: 'hello' });
    });
    $('codeInput').addEventListener('input', function (e) {
      e.target.value = e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 4);
    });
    $('btnShare').addEventListener('click', function () {
      var code = (S.room && S.room.code) || el.codeBig.textContent;
      shareText('تعالى نلعب «ارسمها» — نفس الكلمة للاتنين واللي التطبيق يخمّنه الأول يكسب. كود الغرفة: ' + code + '\n' + location.href);
    });
    $('btnLeaveRoom').addEventListener('click', function () { leaveRoom(); goHome(); });
    el.overlay.addEventListener('click', function (e) {
      if (e.target === el.overlay && !S.running) closeSheet();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { if (!el.overlay.hidden && !S.running) closeSheet(); }
    });
  }

  /* ----------------------------------------------------------------- boot */
  function boot() {
    loadModel();
    bindUi();
    bindPad();
    resizePad();
    show('home');
    // test hooks (harmless in normal use)
    window.__game = {
      S: S,
      CFG: CFG,
      predict: predict,
      rasterize: rasterize,
      labels: AR,
      start: startSession,
      setWord: function (w) {
        var i = AR.indexOf(w);
        if (i < 0) return -1;
        S.target = i; S.targetWord = w; el.targetWord.textContent = w;
        return i;
      },
      drawStrokes: function (strokes) {
        S.strokes = strokes.map(function (st) { return st.map(function (p) { return { x: p[0], y: p[1] }; }); });
        redraw();
        return S.strokes.length;
      }
    };
    document.body.dataset.ready = '1';
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
