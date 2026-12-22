/* The logo at the bottom and the wheel it opens. See ui/dial.py.
   Every resting state is plain CSS; what runs here only moves things into it,
   so with reduced motion, or if an animation is refused, nothing is missing. */
(function () {
  if (window.__cxDial) return;
  window.__cxDial = true;

  var ITEMS = /*ITEMS*/[];
  var N = ITEMS.length, STEP = 360 / N, D = document;
  var calmQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  function calm() { return calmQuery.matches || !D.body.animate; }

  // ---------------------------------------------------------------- elements
  function el(tag, cls, into, html) {
    var e = D.createElement(tag);
    if (cls) e.className = cls;
    if (html) e.innerHTML = html;
    if (into) into.appendChild(e);
    return e;
  }
  var old = D.getElementById('cxd');
  if (old) old.remove();
  var root = el('div', ''); root.id = 'cxd'; root.dir = 'rtl';
  var veil = el('div', 'cxd-veil', root);
  var reels = el('div', 'cxd-reels', root);
  var strips = [0, 1, 2].map(function (k) { return el('div', 'cxd-reel r' + k, reels); });

  var phone = el('button', 'cxd-phone', root); phone.type = 'button';
  var glass = el('span', 'cxd-glass', phone);
  el('span', 'cxd-isle', phone);
  var shot = el('span', 'cxd-shot', glass);
  var brand = el('span', 'cxd-brand', shot, '<i></i><b>CARN-X</b>');
  var card = el('span', 'cxd-card', shot);
  var mini = el('i', 'cxd-mini', card);
  var title = el('b', 'cxd-title', card);
  var about = el('span', 'cxd-about', card);
  el('span', 'cxd-lines', shot, '<i></i><i></i><i></i>');
  var focus = el('span', 'cxd-focus', phone, '<i></i><i></i><i></i><i></i><b dir="ltr">1.0\u00d7</b>');
  var zoom = focus.lastChild;
  var hero = el('i', 'cxd-hero', phone);

  var wheel = el('div', 'cxd-wheel', root);
  var disc = el('div', 'cxd-disc', wheel);
  el('i', 'cxd-shine', disc);
  var ring = el('div', 'cxd-ring', wheel);
  var marks = '', long = '', a;
  for (a = 0; a < 360; a += 2) {
    var t = a * Math.PI / 180, big = a % STEP === 0, r0 = big ? 90 : a % 10 === 0 ? 92 : 94;
    var seg = 'M' + (100 + r0 * Math.sin(t)).toFixed(2) + ' ' + (100 - r0 * Math.cos(t)).toFixed(2) +
      'L' + (100 + 97 * Math.sin(t)).toFixed(2) + ' ' + (100 - 97 * Math.cos(t)).toFixed(2);
    if (big) long += seg; else marks += seg;
  }
  el('div', 'cxd-ticks', ring, '<svg viewBox="0 0 200 200" fill="none" stroke="#fff">' +
    '<path stroke-width=".45" opacity=".5" d="' + marks + '"/><path stroke-width=".9" d="' + long + '"/></svg>');
  var spokes = ITEMS.map(function (it, i) {
    var s = el('button', 'cxd-item cxd-s' + i, ring);
    s.type = 'button';
    s.style.setProperty('--a', -i * STEP + 'deg');
    s.innerHTML = '<span></span><i></i>';
    s.firstChild.textContent = it.label;
    s.setAttribute('aria-label', it.label);
    return s;
  });
  el('i', 'cxd-needle', wheel);
  var moons = el('div', 'cxd-moons', root);
  [0, 3, 5, 7, 8, 10].forEach(function (k, i) {
    el('i', 'cxd-s' + k, moons).style.setProperty('--a', i * 60 + 'deg');
  });

  var shut = el('button', 'cxd-side shut', root, '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>');
  var more = el('button', 'cxd-side more', root,
    '<svg viewBox="0 0 24 24"><path d="M6 9h.01M12 9h.01M18 9h.01M6 15h.01M12 15h.01M18 15h.01"/></svg>');
  shut.type = more.type = 'button';
  shut.setAttribute('aria-label', 'סגירת הגלגל');
  more.setAttribute('aria-label', 'רשימת כל המסכים');

  var sheet = el('div', 'cxd-sheet', root);
  sheet.setAttribute('role', 'group');
  sheet.setAttribute('aria-label', 'כל המסכים');
  var count = el('p', '', sheet);
  var rows = ITEMS.map(function (it, i) {
    var b = el('button', 'cxd-s' + i, sheet, '<i></i><span></span><svg viewBox="0 0 24 24"><path pathLength="1" d="M5 13l4.5 4.5L19 7"/></svg>');
    b.type = 'button';
    b.children[1].textContent = it.label;
    return b;
  });

  var coin = el('button', 'cxd-coin', root, '<i class="cxd-halo"></i><i class="cxd-face"></i><i class="cxd-tile"></i>');
  coin.type = 'button';
  var tile = coin.lastChild;
  var hint = el('p', 'cxd-hint', root);
  var portal = el('div', 'cxd-portal', root);
  portal.setAttribute('aria-hidden', 'true');
  var sparks = el('canvas', 'cxd-sparks', root);
  D.body.appendChild(root);

  // ------------------------------------------------------------------- state
  var at = 0, sel = 0, rot = 0, isOpen = false, busy = false, seen = {};
  try { seen = JSON.parse(sessionStorage.getItem('cxd-seen') || '{}'); } catch (e) { /* private mode */ }

  function place() {
    var m = D.querySelector('.cx-at');
    return m ? +m.getAttribute('data-at') : at;
  }
  function mark(i) {
    seen[i] = 1;
    try { sessionStorage.setItem('cxd-seen', JSON.stringify(seen)); } catch (e) { /* private mode */ }
  }

  // play from these frames into whatever the CSS says; nothing when motion is off
  function play(e, frames, ms, o) {
    if (calm() || !e) return null;
    o = o || {};
    return e.animate(frames, {
      duration: ms, delay: o.wait || 0, easing: o.ease || 'cubic-bezier(.16,.9,.24,1)',
      fill: o.keep ? 'both' : 'backwards', composite: 'replace'
    });
  }
  function after(ms, fn) { return setTimeout(fn, calm() ? 0 : ms); }

  // ---------------------------------------------------------------- lightning
  var g = sparks.getContext('2d'), live = [], frame = 0, W = 0, H = 0;
  function fit() {
    var k = Math.min(2, window.devicePixelRatio || 1);
    W = window.innerWidth; H = window.innerHeight;
    sparks.width = W * k; sparks.height = H * k;
    g.setTransform(k, 0, 0, k, 0, 0);
  }
  function add(ms, draw) {
    if (calm()) return;
    if (!live.length) fit();
    live.push({ t0: performance.now(), ms: ms, draw: draw });
    if (!frame) frame = requestAnimationFrame(tick);
  }
  function tick(now) {
    g.clearRect(0, 0, W, H);
    live = live.filter(function (f) { return now - f.t0 < f.ms; });
    live.forEach(function (f) {
      g.save(); f.draw(Math.max(0, (now - f.t0) / f.ms)); g.restore();
    });
    frame = live.length ? requestAnimationFrame(tick) : 0;
  }
  function crooked(x0, y0, x1, y1, bend) {
    var pts = [[x0, y0], [x1, y1]], k, i, next;
    for (k = 0; k < 6; k++) {
      next = [pts[0]];
      for (i = 1; i < pts.length; i++) {
        next.push([(pts[i - 1][0] + pts[i][0]) / 2 + (Math.random() - 0.5) * bend,
          (pts[i - 1][1] + pts[i][1]) / 2 + (Math.random() - 0.5) * bend * 0.6], pts[i]);
      }
      pts = next; bend *= 0.55;
    }
    return pts;
  }
  function line(pts, upto) {
    g.beginPath();
    for (var i = 0; i < pts.length * upto; i++) g[i ? 'lineTo' : 'moveTo'](pts[i][0], pts[i][1]);
    g.stroke();
  }
  // a bolt is drawn three times: wide and faint, then its colour, then white
  function bolt(x0, y0, x1, y1, hue, ms) {
    var main = crooked(x0, y0, x1, y1, 120), arms = [];
    for (var k = 0; k < 4; k++) {
      var p = main[8 + Math.floor(Math.random() * 40)];
      arms.push(crooked(p[0], p[1], p[0] + (Math.random() - 0.5) * 190, p[1] + 40 + Math.random() * 90, 50));
    }
    add(ms, function (t) {
      var fade = t < 0.3 ? 1 : (1 - t) * (0.7 + 0.5 * Math.sin(t * 60));
      g.lineCap = 'round'; g.lineJoin = 'round';
      [[13, 0.16, hue], [5, 0.5, hue], [1.8, 1, '#fff']].forEach(function (p) {
        g.lineWidth = p[0]; g.strokeStyle = p[2]; g.globalAlpha = Math.max(0, p[1] * fade);
        line(main, Math.min(1, t * 5));
        if (t > 0.12) arms.forEach(function (m) { g.lineWidth = p[0] * 0.5; line(m, Math.min(1, (t - 0.12) * 6)); });
      });
    });
  }
  function burst(x, y, n, speed, ms) {
    var bits = [], inks = ['#BFE3FF', '#4FB8FF', '#FF7AD9', '#FFD166', '#fff'];
    for (var i = 0; i < n; i++) {
      var th = Math.random() * 6.283, v = speed * (0.3 + Math.random());
      bits.push([Math.cos(th) * v, Math.sin(th) * v - speed * 0.35, 1 + Math.random() * 2.2, inks[i % 5]]);
    }
    add(ms, function (t) {
      g.globalAlpha = 1 - t * t;
      bits.forEach(function (b) {
        var u = 1 - Math.pow(1 - t, 2.4), px = x + b[0] * u, py = y + b[1] * u + 150 * t * t;
        g.strokeStyle = b[3]; g.lineWidth = b[2]; g.lineCap = 'round';
        g.beginPath(); g.moveTo(px, py); g.lineTo(px - b[0] * 0.05 * (1 - t), py - b[1] * 0.05 * (1 - t)); g.stroke();
      });
    });
  }
  function ripple(x, y, r, ms, colour) {
    add(ms, function (t) {
      var u = 1 - Math.pow(1 - t, 3);
      g.globalAlpha = (1 - t) * 0.9; g.strokeStyle = colour;
      g.lineWidth = 1 + 9 * (1 - t); g.beginPath(); g.arc(x, y, 20 + r * u, 0, 6.283); g.stroke();
      g.lineWidth = 1.2; g.globalAlpha *= 0.7; g.beginPath(); g.arc(x, y, 12 + r * 0.7 * u, 0, 6.283); g.stroke();
    });
  }
  function middle(e) {
    var b = e.getBoundingClientRect();
    return [b.left + b.width / 2, b.top + b.height / 2, b.width];
  }

  // ---------------------------------------------------------------- first visit
  // a beam comes down and draws the logo into its place
  function arrive() {
    root.classList.add('ready');
    if (calm()) return;
    try {
      if (sessionStorage.getItem('cxd-here')) return;
      sessionStorage.setItem('cxd-here', '1');
    } catch (e) { return; }
    var c = middle(coin), x = c[0], top = c[1] - 30, size = 60;
    play(coin, [{ opacity: 0 }, { opacity: 1 }], 260, { wait: 420 });
    play(tile, [{ clipPath: 'inset(0 0 100% 0)' }, { clipPath: 'inset(0 0 0% 0)' }], 1100, { wait: 560, ease: 'linear' });
    add(1750, function (t) {
      var fall = Math.min(1, t / 0.3), cut = Math.max(0, Math.min(1, (t - 0.32) / 0.63));
      var y = fall < 1 ? top * fall * fall : top + size * cut, w = x + Math.sin(t * 46) * 24 * (cut ? 1 : 0);
      var fade = t > 0.94 ? (1 - t) / 0.06 : 1;
      [[26, 0.12, '#1F62F2'], [9, 0.45, '#4FB8FF'], [2.4, 1, '#fff']].forEach(function (p) {
        g.globalAlpha = p[1] * fade; g.strokeStyle = p[2]; g.lineWidth = p[0];
        g.beginPath(); g.moveTo(x, 0); g.lineTo(w, y); g.stroke();
      });
      if (cut > 0 && Math.random() < 0.3) burst(w, y, 5, 46, 420);
    });
    after(1750, function () {
      ripple(x, c[1], 120, 900, '#4FB8FF'); burst(x, c[1], 26, 130, 800);
      if (!isOpen) play(coin, [{ scale: 1 }, { scale: 1.22 }, { scale: 1 }], 520);
    });
  }

  // ------------------------------------------------------------------- wheel
  function show(i) {
    var changed = sel !== i;
    sel = i;
    spokes.forEach(function (s, k) {
      var far = Math.abs(((k - rot / STEP) % N + N + N / 2) % N - N / 2);
      s.classList.toggle('on', k === i);
      s.classList.toggle('far', far > 2.6);
      s.tabIndex = far > 2.6 ? -1 : 0;
    });
    mini.className = 'cxd-mini cxd-m' + i;
    hero.className = 'cxd-hero cxd-s' + i;
    title.textContent = ITEMS[i].label;
    about.textContent = ITEMS[i].about;
    phone.setAttribute('aria-label', 'פתיחת המסך ' + ITEMS[i].label);
    hint.textContent = i === at ? 'מסובבים את הגלגל כדי לבחור מסך' : 'לחיצה על המטבע פותחת את המסך';
    coin.setAttribute('aria-label', !isOpen ? 'פתיחת גלגל המסכים' : i === at ? 'חזרה למסך' : 'פתיחת המסך ' + ITEMS[i].label);
    if (changed && isOpen) refocus();
  }
  // the picture in the phone jumps closer in steps, the way a digital zoom does
  function refocus() {
    if (calm()) return;
    play(shot, [{ transform: 'scale(2.6)' }, { transform: 'scale(1)' }], 460, { ease: 'steps(5,end)' });
    play(focus, [{ scale: 1.25, opacity: 1 }, { scale: 1, opacity: 1, offset: 0.5 }, { scale: 1, opacity: 0.55 }], 700);
    play(hero, [{ transform: 'translate(30px,60px) scale(.3) rotate(-40deg)' }, { transform: 'none' }], 620,
      { ease: 'cubic-bezier(.2,1.5,.4,1)' });
    var k = 0, id = setInterval(function () {
      k++; zoom.textContent = Math.max(1, 2.6 - k * 0.32).toFixed(1) + '\u00d7';
      if (k >= 5) { clearInterval(id); zoom.textContent = '1.0\u00d7'; }
    }, 92);
  }
  function turn(to, soft) {
    rot = to;
    root.classList.toggle('drag', !soft);
    ring.style.transform = 'rotate(' + rot + 'deg)';
    root.style.setProperty('--turn', (rot / STEP).toFixed(3));
    strips.forEach(function (s, k) {
      s.style.transform = 'translate3d(' + (((rot / STEP) % N) * (k === 1 ? -26 : 18 + k * 10)).toFixed(1) + 'px,0,0)';
    });
    show(((Math.round(rot / STEP) % N) + N) % N);
  }
  function near(i) { // the shortest way round to screen i
    var now = Math.round(rot / STEP), d = ((i - now) % N + N) % N;
    return (now + (d > N / 2 ? d - N : d)) * STEP;
  }

  // ------------------------------------------------------------- open and close
  function shatter() {
    var n = 14, k;
    for (k = 0; k < n; k++) {
      var s = el('i', 'cxd-shard', coin), a0 = (k / n) * 6.283, a1 = ((k + 1) / n) * 6.283, am = (a0 + a1) / 2;
      var pt = function (th) {
        var c = Math.cos(th), q = Math.sin(th), m = 50 / Math.max(Math.abs(c), Math.abs(q));
        return (50 + c * m).toFixed(1) + '% ' + (50 + q * m).toFixed(1) + '%';
      };
      s.style.clipPath = 'polygon(50% 50%,' + pt(a0) + ',' + pt(am) + ',' + pt(a1) + ')';
      var far = 70 + Math.random() * 90;
      var an = play(s, [{ transform: 'none', opacity: 1 },
        { transform: 'translate(' + Math.cos(am) * far + 'px,' + (Math.sin(am) * far - 40) + 'px) rotate(' +
          (Math.random() * 500 - 250) + 'deg) scale(.4)', opacity: 0 }], 760 + Math.random() * 300, { keep: true });
      if (an) an.onfinish = function () { this.remove(); }.bind(s); else s.remove();
    }
  }
  function open() {
    if (isOpen || busy) return;
    at = place(); mark(at); isOpen = true;
    var c = middle(coin);
    fit();
    root.classList.add('open'); D.documentElement.classList.add('cxd-on');
    coin.setAttribute('aria-expanded', 'true');
    rot = at * STEP; turn(rot, false); root.classList.remove('drag');
    if (calm()) return;

    // sharp zoom on the logo, two bolts, and its frame breaks
    bolt(c[0] - 120, -10, c[0], c[1], '#4FB8FF', 620);
    after(110, function () { bolt(c[0] + 150, -10, c[0], c[1], '#FF7AD9', 560); });
    ripple(c[0], c[1], Math.max(W, 420) * 0.8, 1300, '#4FB8FF');
    burst(c[0], c[1], 46, 210, 1000);
    shatter();
    var up = c[1] - middle(coin)[1];
    play(coin, [
      { transform: 'translateY(' + up + 'px) scale(.72)' },
      { transform: 'translateY(' + up + 'px) scale(1.25)', offset: 0.09, easing: 'steps(1,end)' },
      { transform: 'translateY(' + up + 'px) scale(.8)', offset: 0.3 },
      { transform: 'none' }], 1250);
    // liquid glass swells out of it
    play(disc, [
      { transform: 'scale(.12)', borderRadius: '50%', opacity: 0 },
      { transform: 'scale(.3,.42)', borderRadius: '38% 62% 55% 45% / 60% 42% 58% 40%', opacity: 1, offset: 0.2 },
      { transform: 'scale(.86,.74)', borderRadius: '58% 42% 46% 54% / 44% 58% 42% 56%', offset: 0.55 },
      { transform: 'scale(1.05)', borderRadius: '49% 51% 52% 48% / 51% 48% 52% 49%', offset: 0.8 },
      { transform: 'none', borderRadius: '50%' }], 1500, { wait: 260 });
    play(ring.firstChild, [{ transform: 'rotate(-230deg) scale(.5)', opacity: 0 }, { transform: 'none', opacity: 1 }], 1500, { wait: 620 });
    // the screens go round the coin and settle on the arc, one after another
    spokes.forEach(function (s, i) {
      var k = ((i - at) % N + N) % N, order = Math.min(k, N - k) * 2 - (k > N / 2 ? 1 : 0);
      play(s, [
        { transform: 'rotate(' + (-i * STEP + 300) + 'deg) translateY(calc(var(--R) * -.12)) scale(.1)', opacity: 0 },
        { opacity: 1, offset: 0.35 },
        { transform: 'rotate(' + -i * STEP + 'deg) translateY(calc(var(--R) * -.7)) scale(1)', opacity: 1 }],
      1300, { wait: 720 + order * 95 });
    });
    play(moons, [{ opacity: 0, scale: 0.2 }, { opacity: 1, scale: 1 }], 900, { wait: 520 });
    strips.forEach(function (s, k) {
      play(s, [{ translate: (k % 2 ? -110 : 110) + 'vw 0', opacity: 0 }, { opacity: 0.85, offset: 0.35 }, { translate: '0 0' }], 1700, { wait: 380 + k * 160 });
    });
    play(phone, [
      { transform: 'perspective(900px) translateY(62vh) rotateX(-58deg) rotateY(24deg) scale(.5)', opacity: 0 },
      { opacity: 1, offset: 0.3 },
      { transform: 'none', opacity: 1 }], 1500, { wait: 900 });
    play(hero, [{ transform: 'translate(20px,70px) scale(0) rotate(-120deg)' }, { transform: 'none' }], 900,
      { wait: 1950, ease: 'cubic-bezier(.2,1.5,.4,1)' });
    play(focus, [{ scale: 1.6, opacity: 0 }, { scale: 1, opacity: 1, offset: 0.6 }, { scale: 1, opacity: 0.55 }], 900, { wait: 2050 });
    [shut, more, hint].forEach(function (e, k) {
      play(e, [{ transform: 'translateY(40px)', opacity: 0 }, { transform: 'none', opacity: 1 }], 700, { wait: 1500 + k * 120 });
    });
  }
  function rest() {
    root.classList.remove('open', 'list', 'leave');
    D.documentElement.classList.remove('cxd-on');
    coin.setAttribute('aria-expanded', 'false');
    isOpen = false; show(sel);
  }
  function close() {
    if (!isOpen || busy) return;
    if (calm()) { rest(); return; }
    busy = true; root.classList.add('leave');
    D.documentElement.classList.remove('cxd-on');
    setTimeout(function () { busy = false; rest(); }, 460);
  }

  // ------------------------------------------------------- going to a screen
  function press(i) {
    var row = D.querySelectorAll('.st-key-cx_nav [role="radiogroup"] label')[i];
    if (row) row.click();
    return !!row;
  }
  function state() {
    var app = D.querySelector('[data-testid="stApp"]');
    return {
      here: place(),
      cards: D.querySelectorAll('[data-testid="stMain"] [class*="st-key-card_"]').length,
      done: !app || app.getAttribute('data-test-script-state') !== 'running'
    };
  }
  // letters of one line. A run of Latin words stays in one piece, or the
  // right-to-left line would swap its words
  function letters(into, text) {
    var out = [];
    (text.match(/[A-Za-z][A-Za-z ]*[A-Za-z]|[^ ]+/g) || []).forEach(function (run) {
      var word = el('span', 'w', into);
      word.dir = /[A-Za-z]/.test(run) ? 'ltr' : 'rtl';
      run.split('').forEach(function (ch) {
        var s = el('span', '', word);
        s.textContent = ch === ' ' ? '\u00a0' : ch;
        out.push(s);
      });
    });
    return out;
  }
  function circle(r, x, y) { return 'circle(' + r + 'px at ' + x + 'px ' + y + 'px)'; }
  // the whole screen with a round hole in it
  function hole(r, x, y) {
    var p = ['0px 0px', '0px ' + H + 'px', W + 'px ' + H + 'px', W + 'px 0px', '0px 0px'], k;
    for (k = 0; k <= 40; k++) {
      var th = (k / 40) * 6.283;
      p.push((x + r * Math.sin(th)).toFixed(1) + 'px ' + (y - r * Math.cos(th)).toFixed(1) + 'px');
    }
    p.push('0px 0px');
    return 'polygon(evenodd,' + p.join(',') + ')';
  }
  function go(i) {
    if (busy) return;
    if (i === place()) { close(); return; }
    mark(i);
    if (!press(i)) { close(); return; }
    if (calm()) { at = i; rest(); return; }
    busy = true; at = i;
    D.documentElement.classList.add('cxd-hold');
    fit();
    var from = middle(phone), x = from[0], y = from[1], far = Math.hypot(W, H);
    if (!from[2]) { x = W / 2; y = H / 2; }
    portal.innerHTML = ''; portal.className = 'cxd-portal on cxd-s' + i;
    var talk = i === 10;
    var storm = el('div', 'cxd-storm', portal), words = [];
    ITEMS.forEach(function (it, k) { if (k !== i) words.push(it.label); });
    words = words.concat(['O(log n)', '\u2207f', '\u222b p dx', '\u03a3 x\u1d62', '\u0394t \u2192 0', '\u0398(n)', 'e\u2071\u03c0 + 1 = 0', '\u03c9(n)', '\u2202V/\u2202t']);
    if (talk) {
      // the assistant: messages pile up from the bottom until they fill the screen
      ['כמה כסף שמת?', '$', 'באיזה שער?', '1x', '2x', '\u222b', 'ומה עכשיו?', '\u03a3', 'רגע, מחשב', '\u2026', '\u2248', 'הנה הטווח']
        .forEach(function (w, k) {
          var b = el('p', k % 2 ? 'me' : '', storm); b.textContent = w; b.dir = 'auto';
          b.style.top = 90 - k * 7.4 + '%';
          play(b, [{ transform: 'translateY(60vh) scale(.3)', opacity: 0 }, { transform: 'none', opacity: 1 }], 520,
            { wait: 260 + k * 62, ease: 'cubic-bezier(.2,1.4,.4,1)' });
        });
      storm.classList.add('talk');
    } else {
      words.forEach(function (w, k) {
        var s = el('span', '', storm), th = k * 2.4, q = 26 + (k % 5) * 9;
        s.textContent = w; s.dir = /[A-Za-z]/.test(w) ? 'ltr' : 'auto';
        play(s, [
          { transform: 'translate(-50%,-50%) translate(' + Math.cos(th) * q * 0.2 + 'vw,' + Math.sin(th) * q * 0.2 + 'vh) scale(.15) rotate(' + (k % 7 - 3) * 6 + 'deg)', opacity: 0 },
          { opacity: 0.95, offset: 0.35 },
          { transform: 'translate(-50%,-50%) translate(' + Math.cos(th) * q * 2.4 + 'vw,' + Math.sin(th) * q * 2.2 + 'vh) scale(3.4) rotate(' + (k % 7 - 3) * 14 + 'deg)', opacity: 0 }],
        1250, { wait: 160 + k * 46, ease: 'cubic-bezier(.5,.05,.8,.6)', keep: true });
      });
    }
    el('i', 'cxd-sign', portal);
    var name = el('div', 'cxd-name', portal);
    letters(name, ITEMS[i].label).forEach(function (s, k) {
      play(s, [
        { transform: 'translate(' + (k % 2 ? 1 : -1) * (40 + k * 16) + 'vw,' + (k % 3 - 1) * 46 + 'vh) rotate(' + (k % 2 ? 260 : -220) + 'deg) scale(3)', opacity: 0 },
        { transform: 'translateY(-14px) rotate(-6deg) scale(1.08)', opacity: 1, offset: 0.72 },
        { transform: 'none', opacity: 1 }], 900, { wait: 420 + k * 55 });
    });
    var list = el('div', 'cxd-steps', portal), steps = ['המסך נפתח', 'הכרטיסים במקום', 'החישוב הסתיים'].map(function (w, k) {
      var p = el('p', '', list, '<svg viewBox="0 0 24 24"><path pathLength="1" d="M5 13l4.5 4.5L19 7"/></svg><span></span>');
      p.lastChild.textContent = w;
      play(p, [{ transform: 'scale(0)', opacity: 0 }, { transform: 'scale(1.12)', opacity: 1, offset: 0.6 }, { transform: 'none' }], 420,
        { wait: 900 + k * 110 });
      return p;
    });
    play(portal, [{ clipPath: circle(8, x, y) }, { clipPath: circle(from[2] * 0.6 || 90, x, y), offset: 0.3 }, { clipPath: circle(far, x, y) }], 720,
      { ease: 'cubic-bezier(.6,0,.3,1)' });
    ripple(x, y, far * 0.7, 900, '#FF7AD9');
    after(740, rest);

    // the ticks are true: each one waits for the thing it names
    var t0 = performance.now(), okAt = 0;
    var watch = setInterval(function () {
      var s = state(), t = performance.now() - t0, here = s.here === i;
      if (here) steps[0].classList.add('ok');
      if (here && s.cards) { steps[1].classList.add('ok'); okAt = okAt || t; }
      if (here && s.done) steps[2].classList.add('ok');
      var enough = here && s.done ? 1750 : okAt ? Math.max(okAt + 1400, 2600) : 9000;
      if (t < enough) return;
      clearInterval(watch);
      leave();
    }, 90);
    function leave() {
      D.documentElement.classList.remove('cxd-hold');
      var out = play(portal, [{ clipPath: hole(2, W / 2, H * 0.4) }, { clipPath: hole(far, W / 2, H * 0.4) }], 760,
        { ease: 'cubic-bezier(.6,0,.3,1)', keep: true });
      function end() { portal.className = 'cxd-portal'; portal.innerHTML = ''; if (out) out.cancel(); busy = false; }
      if (out) { out.onfinish = end; setTimeout(function () { if (portal.className !== 'cxd-portal') end(); }, 1200); } else end();
    }
  }

  // ------------------------------------------------------------------- hands
  coin.addEventListener('click', function () { if (!isOpen) open(); else go(sel); });
  phone.addEventListener('click', function () { go(sel); });
  veil.addEventListener('click', close);
  shut.addEventListener('click', close);
  more.addEventListener('click', function () {
    var on = root.classList.toggle('list'), done = 0;
    rows.forEach(function (b, i) {
      b.classList.toggle('ok', !!seen[i]); b.classList.toggle('here', i === at);
      if (seen[i]) done++;
      b.setAttribute('aria-label', ITEMS[i].label + (seen[i] ? ', כבר נפתח' : ''));
      if (on) play(b, [{ transform: 'translateY(26px) scale(.8)', opacity: 0 }, { transform: 'none', opacity: 1 }], 420, { wait: i * 34, ease: 'cubic-bezier(.2,1.4,.4,1)' });
    });
    count.textContent = 'ראית ' + done + ' מתוך ' + N + ' מסכים';
  });
  rows.forEach(function (b, i) { b.addEventListener('click', function () { root.classList.remove('list'); go(i); }); });

  var held = null;
  function angle(e) {
    var c = middle(wheel);
    return Math.atan2(e.clientX - c[0], c[1] - e.clientY) * 180 / Math.PI;
  }
  wheel.addEventListener('pointerdown', function (e) {
    if (!isOpen || busy) return;
    held = { a: angle(e), rot: rot, moved: 0, v: 0, t: e.timeStamp, id: e.pointerId };
  });
  window.addEventListener('pointermove', function (e) {
    if (!held || e.pointerId !== held.id) return;
    var now = angle(e), d = ((now - held.a + 540) % 360) - 180;
    held.moved += Math.abs(d);
    if (held.moved < 2) return;
    held.v = 0.6 * held.v + 0.4 * d / Math.max(4, e.timeStamp - held.t);
    held.a = now; held.t = e.timeStamp;
    turn(rot + d, false);
  }, { passive: true });
  function release(e) {
    if (!held || (e && e.pointerId !== held.id)) return;
    var h = held; held = null;
    if (h.moved < 2) return;
    root.classList.add('slid'); setTimeout(function () { root.classList.remove('slid'); }, 60);
    turn(Math.round((rot + Math.max(-3, Math.min(3, h.v)) * 140) / STEP) * STEP, true);
  }
  window.addEventListener('pointerup', release);
  window.addEventListener('pointercancel', release);
  spokes.forEach(function (s, i) {
    s.addEventListener('click', function () {
      if (root.classList.contains('slid')) return;
      if (i === sel && Math.abs(near(i) - rot) < 1) go(i); else turn(near(i), true);
    });
  });
  root.addEventListener('wheel', function (e) {
    if (!isOpen || busy || root.classList.contains('list')) return;
    e.preventDefault();
    if (root._w && e.timeStamp - root._w < 170) return;
    root._w = e.timeStamp;
    turn((Math.round(rot / STEP) + ((e.deltaY || e.deltaX) > 0 ? 1 : -1)) * STEP, true);
  }, { passive: false });
  D.addEventListener('keydown', function (e) {
    if (!isOpen || busy) return;
    if (e.key === 'Escape') { if (root.classList.contains('list')) root.classList.remove('list'); else close(); coin.focus(); }
    if (e.key === 'ArrowLeft') turn((Math.round(rot / STEP) + 1) * STEP, true);
    if (e.key === 'ArrowRight') turn((Math.round(rot / STEP) - 1) * STEP, true);
  });

  sel = at = place();
  show(at); mark(at);
  // wait for the first screen before the logo arrives
  var wait = setInterval(function () {
    if (!D.querySelector('.cx-page')) return;
    clearInterval(wait); at = place(); mark(at); show(at); setTimeout(arrive, 500);
  }, 200);
})();
