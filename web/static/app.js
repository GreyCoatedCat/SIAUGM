/* SIA UGM — antarmuka chat + penampil sumber PDF (tanpa framework / CDN). */
(() => {
  "use strict";

  const EXAMPLES = [
    "Apa syarat mengajukan cuti akademik dan sampai kapan batas pengajuannya?",
    "Bagaimana prosedur pengajuan penurunan UKT?",
    "Berapa SKS maksimum yang boleh diambil jika IP semester sebelumnya di bawah 2,5?",
    "Kapan semester gasal 2026/2027 dimulai?",
  ];
  const CATEGORY = {
    peraturan: "Peraturan", kalender: "Kalender akademik", ukt: "UKT & registrasi", beasiswa: "Beasiswa",
    penerimaan: "Penerimaan mahasiswa", kurikulum: "Kurikulum", berita: "Berita", lainnya: "Lainnya",
  };

  const $ = (id) => document.getElementById(id);
  const body = document.body;
  const input = $("input"), form = $("composer"), thread = $("thread"), hint = $("hint");
  let maxChars = 600;
  let contactEmail = "";  // dari config.yaml (kontak.email) lewat /api/health
  let controller = null;
  // Fakultas & prodi terpilih = path URL /fakultas/<slug>[/<prodi>]; kosong = semua.
  const URL_SCOPE = location.pathname.match(/^\/fakultas\/([a-z0-9-]+)(?:\/([a-z0-9-]+))?\/?$/) || [];
  let fakultas = URL_SCOPE[1] || "", prodi = URL_SCOPE[2] || "";
  let FAK = [];

  // ------------------------------------------------------------ util
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const withKb = (url, kb) => (kb ? `${url}${url.includes("?") ? "&" : "?"}kb=${encodeURIComponent(kb)}` : url);
  const pages = (s) => (s.page_start ? (s.page_end && s.page_end !== s.page_start ? `hlm. ${s.page_start}–${s.page_end}` : `hlm. ${s.page_start}`) : "");
  const ICON_EXT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6M20 4l-9 9M18 14v6H4V6h6"/></svg>';
  const ICON_PDF = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 2h8l6 6v14H6zM14 2v6h6"/></svg>';

  // ------------------------------------------------------------ markdown ringan (aman: teks di-escape dulu)
  function inline(s, nSources) {
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\[(\d{1,2})\]/g, (m, n) => (+n >= 1 && +n <= nSources ? `<button class="cite" data-n="${n}" type="button" title="Lihat sumber ${n}">${n}</button>` : m));
    return s;
  }

  function markdown(src, nSources) {
    const lines = esc(src).replace(/\r/g, "").split("\n");
    let out = "", para = [], list = [], i = 0;
    const flushPara = () => { if (para.length) { out += `<p>${inline(para.join("<br>"), nSources)}</p>`; para = []; } };
    const closeLists = (depth = 0) => { while (list.length > depth) out += `</li></${list.pop().tag}>`; };
    const isTableSep = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
    const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => inline(c.trim(), nSources));
    while (i < lines.length) {
      const line = lines[i];
      if (/^\s*$/.test(line)) { flushPara(); closeLists(); i++; continue; }
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        flushPara(); closeLists();
        let t = "<table><thead><tr>" + cells(line).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
        i += 2;
        while (i < lines.length && lines[i].includes("|") && !/^\s*$/.test(lines[i])) {
          t += "<tr>" + cells(lines[i]).map((c) => `<td>${c}</td>`).join("") + "</tr>"; i++;
        }
        out += t + "</tbody></table>"; continue;
      }
      const h = line.match(/^\s*(#{1,6})\s+(.*)$/);
      if (h) { flushPara(); closeLists(); const lv = Math.min(4, Math.max(3, h[1].length + 1)); out += `<h${lv}>${inline(h[2], nSources)}</h${lv}>`; i++; continue; }
      const q = line.match(/^\s*&gt;\s?(.*)$/);
      if (q) { flushPara(); closeLists(); out += `<blockquote>${inline(q[1], nSources)}</blockquote>`; i++; continue; }
      const li = line.match(/^(\s*)([-*•]|\d+[.)])\s+(.*)$/);
      if (li) {
        flushPara();
        // Tiap tingkat menyimpan indentasinya: indentasi lebih dalam = tepat satu tingkat baru
        // (2 atau 4 spasi sama saja), lebih dangkal = kembali ke tingkat yang sesuai.
        const ind = li[1].replace(/\t/g, "    ").length;
        const tag = /\d/.test(li[2]) ? "ol" : "ul";
        if (!list.length || ind > list[list.length - 1].ind) {
          out += `<${tag}><li>`; list.push({ tag, ind });
        } else {
          while (list.length > 1 && ind < list[list.length - 1].ind) out += `</li></${list.pop().tag}>`;
          if (list[list.length - 1].tag !== tag) { out += `</li></${list.pop().tag}><${tag}><li>`; list.push({ tag, ind }); }
          else out += "</li><li>";
        }
        out += inline(li[3], nSources); i++; continue;
      }
      if (list.length && /^\s+\S/.test(line)) { out += "<br>" + inline(line.trim(), nSources); i++; continue; }
      closeLists(); para.push(line.trim()); i++;
    }
    flushPara(); closeLists();
    return out;
  }

  // ------------------------------------------------------------ beranda
  function greet() {
    const h = new Date().getHours();
    $("greeting").textContent = h >= 4 && h < 11 ? "Selamat pagi" : h < 15 ? "Selamat siang" : h < 18 ? "Selamat sore" : "Selamat malam";
  }
  function renderExamples() {
    const grid = $("ex-grid");
    EXAMPLES.forEach((q, i) => {
      const b = el("button", "ex", `<b>${String(i + 1).padStart(2, "0")}</b><span>${esc(q)}</span>`);
      b.type = "button";
      b.addEventListener("click", () => { input.value = q; autosize(); ask(); });
      grid.appendChild(b);
    });
  }
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
    const n = input.value.trim().length;
    hint.textContent = n > maxChars * 0.8 ? `${n}/${maxChars} karakter` : "";
    hint.classList.toggle("over", n > maxChars);
  }
  // ------------------------------------------------------------ fakultas & program studi
  const norm = (s) => String(s || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  const curFak = () => FAK.find((x) => x.slug === fakultas);

  function applyScope() {
    const f = curFak();
    if (!f) fakultas = "";
    const p = f && f.prodi.find((x) => x.slug === prodi);
    if (!p) prodi = "";
    $("scope-value").textContent = f ? f.nama : "Semua";
    $("prodi").hidden = !f;
    $("scope").classList.toggle("with-prodi", !!f);
    $("prodi-value").textContent = p ? p.nama : "Semua";
    $("hero-title").textContent = `Ada yang ingin ditanyakan seputar akademik ${f ? `${f.label} ` : ""}UGM?`;
    document.title = f ? `SIA UGM — ${p ? `${p.nama} · ` : ""}${f.label}` : "SIA UGM — Asisten Informasi Akademik";
    const path = f ? `/fakultas/${f.slug}${p ? `/${p.slug}` : ""}` : "/";
    if (location.pathname !== path) history.replaceState(null, "", path + location.search);
  }
  async function loadFakultas() {
    try {
      const r = await fetch("/api/fakultas");
      FAK = (await r.json()).fakultas || [];
    } catch (_) { FAK = []; }
    applyScope();
  }

  // Pemilih buatan sendiri (bukan <select>) agar daftar pilihannya mengikuti tema. Dipakai untuk
  // fakultas dan program studi; kotak cari disembunyikan bila pilihannya sedikit.
  function makePicker(id, { options, selected, onPick, searchFrom = 0 }) {
    const box = $(id), btn = $(`${id}-btn`), menu = $(`${id}-menu`);
    const search = $(`${id}-search`), list = $(`${id}-list`), find = search.parentElement;
    let items = [], active = -1;
    const keyTarget = () => (find.hidden ? list : search);

    function render() {
      const q = norm(search.value.trim()), cur = selected();
      list.innerHTML = "";
      items = [];
      options(q).forEach((o) => {
        if (o === "sep") { list.appendChild(el("li", "scope-sep")); return; }
        const li = el("li", "scope-opt" + (o.value === cur ? " selected" : ""),
          `<span class="n">${esc(o.name)}</span>${o.sub ? `<span class="p">${esc(o.sub)}</span>` : ""}`);
        li.id = `${id}-opt-${o.value || "semua"}`;
        li.dataset.value = o.value;
        if (o.also) li.dataset.also = o.also;
        li.setAttribute("role", "option");
        li.setAttribute("aria-selected", String(o.value === cur));
        list.appendChild(li);
        items.push(li);
      });
      if (!items.length) list.appendChild(el("li", "scope-empty", "Tidak ditemukan"));
      setActive(Math.max(0, items.findIndex((x) => x.dataset.value === cur)), true);
    }
    function setActive(i, scroll) {
      items[active]?.classList.remove("active");
      active = items.length ? Math.min(Math.max(i, 0), items.length - 1) : -1;
      const li = items[active];
      if (!li) { keyTarget().removeAttribute("aria-activedescendant"); return; }
      li.classList.add("active");
      keyTarget().setAttribute("aria-activedescendant", li.id);
      if (scroll) li.scrollIntoView({ block: "nearest" });
    }
    function open() {
      if (!menu.hidden) return;
      search.value = "";
      find.hidden = options("").filter((o) => o !== "sep").length < searchFrom;
      // Buka ke atas bila ruang di bawah sempit (kotak tanya menempel di dasar layar saat chat).
      const r = btn.getBoundingClientRect();
      const below = innerHeight - r.bottom, above = r.top - 64;
      box.classList.toggle("up", below < 380 && above > below);
      menu.style.left = "";
      menu.hidden = false;
      const over = menu.getBoundingClientRect().right - (document.documentElement.clientWidth - 12);
      if (over > 0) menu.style.left = `${-over}px`;  // jangan sampai keluar layar (HP)
      btn.setAttribute("aria-expanded", "true");
      render();
      keyTarget().focus({ preventScroll: true });
    }
    function close(refocus) {
      if (menu.hidden) return;
      menu.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      if (refocus) btn.focus();
    }
    function pick(li) {
      onPick(li.dataset.value, li);
      close(false);
      input.focus();
    }

    btn.addEventListener("click", () => (menu.hidden ? open() : close(true)));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); open(); }
    });
    search.addEventListener("input", render);
    menu.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); setActive(active + 1, true); }
      else if (e.key === "ArrowUp") { e.preventDefault(); setActive(active - 1, true); }
      else if (e.key === "Enter") { e.preventDefault(); if (items[active]) pick(items[active]); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
      else if (e.key === "Tab") close(false);
    });
    list.addEventListener("mousedown", (e) => e.preventDefault());  // fokus tetap di kotak cari
    list.addEventListener("click", (e) => { const li = e.target.closest(".scope-opt"); if (li) pick(li); });
    list.addEventListener("mousemove", (e) => {
      const li = e.target.closest(".scope-opt");
      if (li && li !== items[active]) setActive(items.indexOf(li), false);
    });
    document.addEventListener("pointerdown", (e) => { if (!box.contains(e.target)) close(false); });
  }

  makePicker("scope", {
    selected: () => fakultas,
    options: (q) => {
      if (!q) return [{ value: "", name: "Semua fakultas" }, "sep", ...FAK.map((f) => ({ value: f.slug, name: f.nama }))];
      const out = [];
      FAK.forEach((f) => {
        if (norm(f.nama).includes(q) || norm(f.label).includes(q)) return out.push({ value: f.slug, name: f.nama });
        const hits = f.prodi.filter((p) => norm(p.nama).includes(q));  // cari lewat nama prodi juga
        if (hits.length) out.push({
          value: f.slug, name: f.nama, also: hits.length === 1 ? hits[0].slug : "",
          sub: hits.slice(0, 2).map((p) => p.nama).join(", ") + (hits.length > 2 ? ` +${hits.length - 2}` : ""),
        });
      });
      return out;
    },
    // Dipilih lewat pencarian nama prodi yang hanya cocok satu: prodinya ikut terpilih.
    onPick: (slug, li) => { if (slug !== fakultas || li.dataset.also) prodi = li.dataset.also || ""; fakultas = slug; applyScope(); },
  });
  makePicker("prodi", {
    searchFrom: 8,
    selected: () => prodi,
    options: (q) => {
      const ps = curFak()?.prodi || [];
      if (!q) return [{ value: "", name: "Semua program studi" }, "sep", ...ps.map((p) => ({ value: p.slug, name: p.nama }))];
      return ps.filter((p) => norm(p.nama).includes(q)).map((p) => ({ value: p.slug, name: p.nama }));
    },
    onPick: (slug) => { prodi = slug; applyScope(); },
  });

  function newChat() {
    if (controller) controller.abort();
    thread.innerHTML = "";
    body.classList.remove("chatting");
    closeViewer();
    input.value = ""; autosize(); input.focus();
    window.scrollTo({ top: 0 });
  }

  // ------------------------------------------------------------ chat
  function sourceCard(s, msg) {
    const b = el("button", "src" + (msg.cited.has(s.n) ? " cited" : ""));
    b.type = "button"; b.dataset.n = s.n;
    const kind = s.source_type === "pdf" ? '<span class="pdf">PDF</span>' : '<span class="web">WEB</span>';
    const meta = [kind, esc(s.fakultas || ""), esc(pages(s)), esc(CATEGORY[s.category] || "")].filter(Boolean).join(" · ");
    b.innerHTML = `<span class="num">${s.n}</span><span><span class="t">${esc(s.title)}</span><span class="m">${meta}</span></span>`;
    return b;
  }

  function renderSources(msg) {
    const box = msg.sourcesBox;
    box.innerHTML = "";
    if (!msg.sources.length || msg.refused) return;
    const cited = msg.sources.filter((s) => msg.cited.has(s.n));
    const rest = msg.sources.filter((s) => !msg.cited.has(s.n));
    const main = msg.done && cited.length ? cited : msg.sources;
    const label = msg.done && cited.length ? "Sumber yang dirujuk" : msg.failed ? "Dokumen rujukan" : "Sumber dari dokumen resmi";
    box.appendChild(el("div", "sources-label", label));
    const list = el("div", "src-list");
    main.forEach((s) => list.appendChild(sourceCard(s, msg)));
    box.appendChild(list);
    if (msg.done && cited.length && rest.length) {
      const more = el("details", "more", `<summary>${rest.length} potongan lain yang juga diperiksa</summary>`);
      const l2 = el("div", "src-list");
      rest.forEach((s) => l2.appendChild(sourceCard(s, msg)));
      more.appendChild(l2);
      box.appendChild(more);
    }
  }

  function addUser(text) {
    thread.appendChild(el("div", "msg-user", esc(text)));
  }

  function addBot() {
    const wrap = el("div", "msg-bot");
    wrap.appendChild(el("div", "avatar", '<img src="/static/img/ugm-emblem-navy.png" alt="">'));
    const bodyEl = el("div", "bot-body");
    const answer = el("div", "answer", '<div class="status"><span class="dots"><i></i><i></i><i></i></span><span>Mencari di dokumen resmi…</span></div>');
    const notes = el("div");
    const sourcesBox = el("div", "sources");
    bodyEl.append(answer, notes, sourcesBox);
    wrap.appendChild(bodyEl);
    thread.appendChild(wrap);
    const msg = { wrap, answer, notes, sourcesBox, sources: [], cited: new Set(), text: "", done: false, refused: false };
    wrap.addEventListener("click", (e) => {
      const t = e.target.closest(".cite, .src");
      if (!t) return;
      const s = msg.sources.find((x) => x.n === +t.dataset.n);
      if (s) openSource(s, msg);
    });
    return msg;
  }

  function note(msg, text, err = false) {
    msg.notes.appendChild(el("div", "note" + (err ? " err" : ""), esc(text)));
  }

  function status(msg, text) {
    msg.answer.innerHTML = `<div class="status"><span class="dots"><i></i><i></i><i></i></span><span>${esc(text)}</span></div>`;
  }

  let raf = 0;
  function paint(msg) {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      msg.answer.innerHTML = markdown(msg.text, msg.sources.length) || msg.answer.innerHTML;
    });
  }

  function nearBottom() { return window.innerHeight + window.scrollY >= document.body.scrollHeight - 160; }
  function stick(force) { if (force || nearBottom()) window.scrollTo({ top: document.body.scrollHeight }); }

  async function ask() {
    const q = input.value.trim();
    if (!q || body.classList.contains("busy")) return;
    if (q.length > maxChars) { autosize(); return; }
    body.classList.add("chatting", "busy");
    input.value = ""; autosize();
    addUser(q);
    const msg = addBot();
    stick(true);
    controller = new AbortController();
    try {
      const resp = await fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, fakultas: fakultas || null, prodi: prodi || null }), signal: controller.signal,
      });
      if (!resp.ok) {
        let m = `Permintaan gagal (HTTP ${resp.status}).`;
        try { const j = await resp.json(); m = j.error || j.detail || m; } catch (_) { /* abaikan */ }
        throw new Error(m);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (line) handle(msg, JSON.parse(line));
        }
      }
      if (!msg.done && !msg.failed) throw new Error("Koneksi terputus sebelum jawaban selesai.");
    } catch (e) {
      if (e.name === "AbortError") {
        if (!msg.text) msg.answer.innerHTML = '<p class="status">Dihentikan.</p>';
        else note(msg, "Jawaban dihentikan sebelum selesai.");
      } else {
        if (!msg.text) msg.answer.innerHTML = "";
        msg.answer.style.display = msg.text ? "" : "none";
        note(msg, e.message || String(e), true);
      }
    } finally {
      body.classList.remove("busy");
      controller = null;
      input.focus();
    }
  }

  function handle(msg, ev) {
    if (ev.type === "meta") {
      msg.sources = ev.sources || [];
      if (msg.sources.length) status(msg, "Menyusun jawaban dari dokumen…");
      renderSources(msg);
    } else if (ev.type === "wait") {
      // Model sibuk / kena limit: dokumen rujukan sudah tampil di bawah, jadi beri tahu pengguna.
      if (!msg.text && ev.message) status(msg, ev.message);
    } else if (ev.type === "token") {
      msg.text += ev.text;
      paint(msg);
      stick(false);
    } else if (ev.type === "done") {
      msg.done = true;
      msg.refused = !!ev.refused;
      msg.text = ev.answer || msg.text;
      msg.cited = new Set(ev.cited || []);
      cancelAnimationFrame(raf); raf = 0;
      msg.answer.innerHTML = markdown(msg.text, msg.sources.length);
      if (ev.uncited_warning) note(msg, "Jawaban ini tidak menyertakan nomor rujukan. Mohon cek langsung ke dokumen sumber di bawah.");
      renderSources(msg);
      stick(false);
    } else if (ev.type === "error") {
      msg.failed = true;
      if (!msg.text) { msg.answer.innerHTML = ""; msg.answer.style.display = "none"; }
      // sources_shown: model gagal/terlalu lama, tapi dokumen rujukannya sudah ketemu.
      const toSources = ev.sources_shown && msg.sources.length;
      note(msg, ev.message, !toSources);
      if (toSources) renderSources(msg);
    }
  }

  // ------------------------------------------------------------ penampil sumber
  // Semua halaman PDF berderet ke bawah dan bisa di-scroll. Tiap halaman langsung mendapat tempat seukuran
  // aslinya (rasio dari server), jadi posisi scroll tidak melompat saat gambar dimuat. Gambar hanya dimuat
  // untuk halaman di sekitar layar dan dilepas lagi bila sudah jauh, supaya dokumen ratusan halaman tetap ringan.
  const viewer = $("viewer"), vBody = $("v-body"), vPages = $("v-pages");
  const V = { doc: null, kb: null, page: 1, focus: 1, total: 1, highlights: {}, zoom: 1, activeEl: [],
    sheets: [], ratios: [], width: 0 };
  let nearObs = null, farObs = null;

  function setActive(msg, n) {
    V.activeEl.forEach((e) => e.classList.remove("active"));
    V.activeEl = msg ? [...msg.wrap.querySelectorAll(`.cite[data-n="${n}"], .src[data-n="${n}"]`)] : [];
    V.activeEl.forEach((e) => e.classList.add("active"));
  }

  function openViewer() {
    body.classList.add("viewing");
    viewer.setAttribute("aria-hidden", "false");
  }
  function closeViewer() {
    body.classList.remove("viewing");
    viewer.setAttribute("aria-hidden", "true");
    setActive(null);
  }

  function links(info) {
    const box = $("v-links");
    box.innerHTML = "";
    if (info.has_pdf) {
      const a = el("a", "", `${ICON_PDF}<span>Buka PDF lengkap</span>`);
      a.href = `${withKb(`/api/dokumen/${info.doc_id}/pdf`, info.kb)}#page=${V.page}`; a.target = "_blank"; a.rel = "noopener";
      a.id = "v-pdf-link";
      box.appendChild(a);
    }
    if (info.source_url) {
      const a = el("a", "", `${ICON_EXT}<span>${info.has_pdf ? "Sumber di situs UGM" : "Buka halaman asli"}</span>`);
      a.href = info.source_url; a.target = "_blank"; a.rel = "noopener noreferrer";
      box.appendChild(a);
    }
  }

  function renderWidth() {
    const w = vBody.clientWidth - 32;
    return Math.min(1600, Math.max(480, Math.ceil((w * V.zoom * (window.devicePixelRatio || 1)) / 80) * 80));
  }

  const pageUrl = (p) => withKb(`/api/dokumen/${V.doc}/halaman/${p}.png?w=${V.width}`, V.kb);
  function loadSheet(sh) {
    const img = sh.firstChild, url = pageUrl(+sh.dataset.p);
    if (img.dataset.src === url) return;
    img.dataset.src = url;
    img.onload = () => sh.classList.add("ready");
    img.src = url;
  }
  function unloadSheet(sh) {
    const img = sh.firstChild;
    if (!img.dataset.src) return;
    img.removeAttribute("src");
    delete img.dataset.src;
    sh.classList.remove("ready");
  }
  function observe() {
    nearObs?.disconnect();
    farObs?.disconnect();
    // Dimuat bila dalam ±1 layar; jeda singkat agar halaman yang hanya terlewat saat scroll cepat tidak dirender.
    nearObs = new IntersectionObserver((entries) => entries.forEach((e) => {
      clearTimeout(e.target._wait);
      if (e.isIntersecting) e.target._wait = setTimeout(() => loadSheet(e.target), 120);
    }), { root: vBody, rootMargin: "100% 0px" });
    farObs = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (!e.isIntersecting) unloadSheet(e.target);
    }), { root: vBody, rootMargin: "500% 0px" });
    V.sheets.forEach((sh) => { nearObs.observe(sh); farObs.observe(sh); });
  }
  function buildPages() {
    V.width = renderWidth();
    V.sheets = [];
    const frag = document.createDocumentFragment();
    for (let p = 1; p <= V.total; p++) {
      const sh = el("div", "v-sheet");
      sh.dataset.p = p;
      sh.style.aspectRatio = `1 / ${V.ratios[p - 1] || V.ratios[0] || 1.4142}`;
      const img = el("img");
      img.alt = `Halaman ${p}`;
      img.decoding = "async";
      const marks = el("div", "v-marks", (V.highlights[p] || []).map(([x0, y0, x1, y1]) =>
        `<span style="left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%"></span>`).join(""));
      sh.append(img, marks);
      frag.appendChild(sh);
      V.sheets.push(sh);
    }
    vPages.replaceChildren(frag);
    observe();
  }

  // Halaman aktif = halaman yang melewati garis 30% dari atas area baca.
  function currentPage() {
    const y = vBody.scrollTop + vBody.clientHeight * 0.3;
    let lo = 0, hi = V.sheets.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (V.sheets[mid].offsetTop <= y) lo = mid; else hi = mid - 1;
    }
    return lo + 1;
  }
  function setPage(p) {
    V.page = p;
    if (document.activeElement !== $("v-page")) $("v-page").value = p;
    $("v-prev").disabled = p <= 1;
    $("v-next").disabled = p >= V.total;
    const marked = Object.keys(V.highlights).map(Number);
    $("v-jump").style.display = marked.length && !marked.includes(p) ? "" : "none";
    const link = $("v-pdf-link");
    if (link) link.href = `${withKb(`/api/dokumen/${V.doc}/pdf`, V.kb)}#page=${p}`;
  }
  function goTo(p, smooth) {
    if (!V.doc) return;
    p = Math.max(1, Math.min(V.total, p | 0));
    vBody.scrollTo({ top: V.sheets[p - 1].offsetTop - 12, behavior: smooth ? "smooth" : "auto" });
    setPage(p);
  }
  function goToMark(smooth) {
    if (!V.doc) return;
    const p = V.focus, sh = V.sheets[p - 1], boxes = V.highlights[p] || [];
    if (!sh || !boxes.length) return goTo(p, smooth);
    const top = sh.offsetTop + boxes[0][1] * sh.offsetHeight - 80;
    vBody.scrollTo({ top: Math.max(0, top), behavior: smooth ? "smooth" : "auto" });
    setPage(p);
  }
  let scrollRaf = 0;
  vBody.addEventListener("scroll", () => {
    if (scrollRaf || !V.doc) return;
    scrollRaf = requestAnimationFrame(() => { scrollRaf = 0; if (V.doc) setPage(currentPage()); });
  }, { passive: true });

  function setZoom(z) {
    z = Math.max(1, Math.min(2.5, z));
    if (z === V.zoom) return;
    // Pertahankan posisi baca: halaman yang sedang dibaca dan bagian halaman itu.
    const sh = V.doc ? V.sheets[currentPage() - 1] : null;
    const frac = sh ? (vBody.scrollTop - sh.offsetTop) / sh.offsetHeight : 0;
    V.zoom = z;
    vPages.style.width = `${V.zoom * 100}%`;
    $("v-zoom").textContent = `${Math.round(V.zoom * 100)}%`;
    if (!V.doc) return;
    if (sh) vBody.scrollTop = sh.offsetTop + frac * sh.offsetHeight;
    V.width = renderWidth();
    V.sheets.forEach((s) => { if (s.firstChild.dataset.src) loadSheet(s); });  // render ulang yang sudah dimuat
  }

  async function openSource(s, msg) {
    setActive(msg, s.n);
    $("v-badge").textContent = s.n;
    $("v-title").textContent = s.title;
    $("v-meta").textContent = [s.fakultas, CATEGORY[s.category], pages(s)].filter(Boolean).join(" · ");
    $("v-quote-text").textContent = s.text;
    openViewer();
    viewer.classList.add("loading");
    try {
      const r = await fetch(withKb(`/api/sumber/${s.chunk_id}`, s.kb));
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const info = await r.json();
      showInfo(info, info.focus_page || info.page_start || 1, info.highlights || {});
      if (!info.has_pdf) {
        $("v-html").innerHTML = `<p class="lead">Sumber ini berupa halaman web, bukan PDF. Berikut potongan yang dikutip${info.source_url ? "; buka halaman aslinya lewat tautan di atas" : ""}.</p><mark>${esc(info.text)}</mark>`;
      }
    } catch (e) {
      viewer.classList.remove("loading");
      viewer.classList.add("html");
      $("v-html").innerHTML = `<p class="lead">Gagal memuat dokumen (${esc(e.message)}). Potongan yang dikutip:</p><mark>${esc(s.text)}</mark>`;
    }
  }

  function showInfo(info, page, highlights) {
    viewer.classList.remove("loading");
    viewer.classList.toggle("html", !info.has_pdf);
    links(info);
    if (!info.has_pdf) { V.doc = null; vPages.replaceChildren(); return; }
    V.doc = info.doc_id; V.kb = info.kb || null; V.total = info.n_pages || 1; V.highlights = highlights; V.focus = page;
    V.ratios = info.page_ratios || [];
    $("v-total").textContent = V.total;
    $("v-page").max = V.total;
    buildPages();
    goToMark(false);
  }

  async function openDocument(d) {
    $("docs").close();
    setActive(null);
    $("v-badge").textContent = "";
    $("v-title").textContent = d.title;
    $("v-meta").textContent = [d.fakultas, CATEGORY[d.category], d.n_pages ? `${d.n_pages} halaman` : ""].filter(Boolean).join(" · ");
    $("v-quote-text").textContent = "";
    openViewer();
    let info = d;
    if (d.has_pdf) {  // daftar dokumen tidak membawa ukuran halaman
      viewer.classList.add("loading");
      try {
        const r = await fetch(withKb(`/api/dokumen/${d.doc_id}`, d.kb));
        if (r.ok) info = { ...d, ...(await r.json()) };
      } catch (_) { /* tetap tampil dengan ukuran halaman perkiraan */ }
    }
    showInfo(info, 1, {});
    if (!d.has_pdf) {
      $("v-html").innerHTML = d.source_url
        ? `<p class="lead">Dokumen ini berupa halaman web. Buka halaman aslinya lewat tautan di atas.</p>`
        : `<p class="lead">Dokumen ini berupa halaman web yang diunggah admin, tanpa tautan asli. Isinya tetap dipakai sebagai sumber jawaban.</p>`;
    }
  }

  // ------------------------------------------------------------ daftar dokumen
  let docsScope = null;
  async function showDocs() {
    const dlg = $("docs");
    dlg.showModal();
    if (docsScope === `${fakultas}/${prodi}`) return;
    const list = $("docs-list");
    list.innerHTML = '<p class="status"><span class="dots"><i></i><i></i><i></i></span> Memuat…</p>';
    try {
      const scope = `${fakultas}/${prodi}`;
      const r = await fetch("/api/dokumen?" + new URLSearchParams({ fakultas, prodi }));
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const { documents } = await r.json();
      // Dokumen universitas dikelompokkan per kategori; dokumen fakultas per fakultasnya.
      const groups = {}, label = {};
      documents.forEach((d) => {
        const key = d.fakultas ? `f:${d.fakultas}` : d.category || "lainnya";
        label[key] = d.fakultas || CATEGORY[key] || key;
        (groups[key] ||= []).push(d);
      });
      const keys = Object.keys(groups);
      const order = Object.keys(CATEGORY).filter((c) => groups[c])
        .concat(keys.filter((k) => !(k in CATEGORY) && !k.startsWith("f:")))
        .concat(keys.filter((k) => k.startsWith("f:")).sort());
      list.innerHTML = "";
      order.forEach((c) => {
        list.appendChild(el("div", "docs-cat", esc(label[c])));
        groups[c].forEach((d) => {
          const b = el("button", "doc-row", `<span class="t">${esc(d.title)}</span><span class="m">${d.has_pdf ? `PDF · ${d.n_pages} hlm.` : "Halaman web"}</span>`);
          b.type = "button";
          b.addEventListener("click", () => openDocument(d));
          list.appendChild(b);
        });
      });
      docsScope = scope;
    } catch (e) {
      list.innerHTML = `<p class="note err">Gagal memuat daftar dokumen: ${esc(e.message)}</p>`;
    }
  }

  // ------------------------------------------------------------ bantuan
  // Email admin diambil dari server (bukan ditulis di HTML) agar tidak mudah dipanen bot spam.
  function openHelp() {
    if (!contactEmail) return;
    const f = curFak(), p = f?.prodi.find((x) => x.slug === prodi);
    const lines = ["Halo Admin SIA UGM,", "", "Dokumen atau informasi yang saya cari:", "",
      `Fakultas: ${f ? f.label : "Semua"}`, ...(p ? [`Program studi: ${p.nama}`] : []),
      "Judul atau tautan dokumen (bila tahu):", "", ""];
    $("help-mail").href = `mailto:${contactEmail}?subject=${encodeURIComponent("[SIA UGM] Bantuan")}` +
      `&body=${encodeURIComponent(lines.join("\n"))}`;
    $("help-addr").textContent = contactEmail;
    $("help-copy").textContent = "Salin alamat";
    $("help").showModal();
  }
  async function copyEmail() {
    try {
      await navigator.clipboard.writeText(contactEmail);
    } catch (_) {  // tanpa izin clipboard: pilih teksnya agar bisa disalin manual
      const r = document.createRange();
      r.selectNodeContents($("help-addr"));
      getSelection().removeAllRanges();
      getSelection().addRange(r);
      return;
    }
    $("help-copy").textContent = "Tersalin";
  }

  // ------------------------------------------------------------ event
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (body.classList.contains("busy")) { if (controller) controller.abort(); return; }
    ask();
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!body.classList.contains("busy")) ask(); }
  });
  input.addEventListener("input", autosize);
  $("btn-new").addEventListener("click", newChat);
  $("brand").addEventListener("click", newChat);
  $("btn-docs").addEventListener("click", showDocs);
  $("btn-help").addEventListener("click", openHelp);
  $("help-close").addEventListener("click", () => $("help").close());
  $("help").addEventListener("click", (e) => { if (e.target === $("help")) $("help").close(); });
  $("help-copy").addEventListener("click", copyEmail);
  $("docs-close").addEventListener("click", () => $("docs").close());
  $("docs").addEventListener("click", (e) => { if (e.target === $("docs")) $("docs").close(); });
  $("v-close").addEventListener("click", closeViewer);
  $("v-prev").addEventListener("click", () => goTo(V.page - 1, true));
  $("v-next").addEventListener("click", () => goTo(V.page + 1, true));
  $("v-page").addEventListener("change", (e) => goTo(+e.target.value || 1, false));
  $("v-zoom-in").addEventListener("click", () => setZoom(V.zoom + 0.25));
  $("v-zoom-out").addEventListener("click", () => setZoom(V.zoom - 0.25));
  $("v-jump").addEventListener("click", () => goToMark(true));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && body.classList.contains("viewing") && !$("docs").open && !$("help").open) closeViewer();
    if (body.classList.contains("viewing") && V.doc && document.activeElement !== input && document.activeElement?.tagName !== "INPUT") {
      if (e.key === "ArrowLeft") goTo(V.page - 1, true);
      if (e.key === "ArrowRight") goTo(V.page + 1, true);
    }
  });

  greet();
  renderExamples();
  autosize();
  loadFakultas();
  fetch("/api/health").then((r) => r.json()).then((h) => {
    if (h?.limits?.max_question_chars) maxChars = h.limits.max_question_chars;
    contactEmail = h?.kontak?.email || "";
    $("btn-help").hidden = !contactEmail;
  }).catch(() => {});
})();
