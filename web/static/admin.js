/* SIA UGM — panel admin: unggah PDF -> chunking + embedding otomatis di server. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const mb = (n) => `${(n / 1048576).toFixed(n < 1048576 * 10 ? 1 : 0)} MB`;
  const ICON_X = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
  const ICON_DEL = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>';

  const KEY = "siaugm-admin-token";
  let token = sessionStorage.getItem(KEY) || "";
  // Koleksi tujuan: ugm, fakultas/<f>, atau prodi/<f>/<p> (dibuat server saat dokumen pertamanya diunggah).
  let KOL = [], FAK = [], KAT = {}, maxMb = 60, current = "ugm";
  let picked = [];          // berkas yang dipilih, belum diunggah
  const local = [];         // unggahan yang sedang berjalan di browser
  let serverJobs = [];
  let pollTimer = 0;
  const seenDone = new Set();

  // ------------------------------------------------------------ API
  async function api(path, opts = {}) {
    const r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), Authorization: `Bearer ${token}` } });
    const data = await r.json().catch(() => ({}));
    if (r.status === 401) { logout("Token admin salah atau sudah diganti. Silakan masuk lagi."); throw new Error(data.detail || "401"); }
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    return data;
  }

  // ------------------------------------------------------------ masuk / keluar
  function showLogin(err) {
    $("panel").hidden = true;
    $("btn-logout").hidden = true;
    $("login").hidden = false;
    $("login-err").hidden = !err;
    $("login-err").textContent = err || "";
    $("token").focus();
    $("token").select();
  }
  function logout(err) {
    token = "";
    sessionStorage.removeItem(KEY);
    clearTimeout(pollTimer);
    showLogin(err);
  }
  async function login(t) {
    let r, data = {};
    try {
      r = await fetch("/api/admin/status", { headers: { Authorization: `Bearer ${t}` } });
      data = await r.json().catch(() => ({}));
    } catch (_) { showLogin("Server tidak bisa dihubungi."); return; }
    if (!r.ok) { token = ""; sessionStorage.removeItem(KEY); showLogin(data.detail || `HTTP ${r.status}`); return; }
    token = t;
    sessionStorage.setItem(KEY, t);
    KAT = data.kategori || {};
    FAK = data.fakultas || [];
    maxMb = data.max_upload_mb || 60;
    serverJobs = data.jobs || [];
    serverJobs.filter((j) => j.finished).forEach((j) => seenDone.add(j.id));
    renderKategori();
    setKoleksi(data.koleksi || []);
    $("login").hidden = true;
    $("panel").hidden = false;
    $("btn-logout").hidden = false;
    $("token").value = "";
    renderJobs();
    loadDocs();
    poll();
  }

  // ------------------------------------------------------------ koleksi
  const kolOf = (name) => KOL.find((k) => k.name === name);
  const fakOf = (name) => {  // -> [fakultas, prodi | undefined] untuk fakultas/<f> & prodi/<f>/<p>
    const m = name.match(/^(?:fakultas\/([^/]+)|prodi\/([^/]+)\/([^/]+))$/);
    if (!m) return [];
    const f = FAK.find((x) => x.slug === (m[1] || m[2]));
    return [f, m[3] && f ? f.prodi.find((p) => p.slug === m[3]) : undefined];
  };
  function kolLabel(name) {
    const [f, p] = fakOf(name);
    if (p) return `Program Studi ${p.nama}`;
    return (kolOf(name) || {}).label || (f ? f.label : name === "ugm" ? "Universitas (semua fakultas)" : name);
  }
  const nDocs = (name) => (kolOf(name) || {}).n_documents || 0;
  const withCount = (label, n) => (n ? `${label} (${n} dokumen)` : label);

  function setKoleksi(list) {
    KOL = list;
    const sel = $("koleksi");
    if (!sel.options.length) {
      ["ugm", ...FAK.map((f) => f.slug)].forEach((v) => { const o = el("option"); o.value = v; sel.appendChild(o); });
      sel.value = "ugm";
    }
    [...sel.options].forEach((o) => {
      if (o.value === "ugm") { o.textContent = withCount("Universitas (semua fakultas)", nDocs("ugm")); return; }
      const f = FAK.find((x) => x.slug === o.value);
      const n = nDocs(`fakultas/${f.slug}`) + f.prodi.reduce((a, p) => a + nDocs(`prodi/${f.slug}/${p.slug}`), 0);
      o.textContent = withCount(f.label, n);
    });
    renderProdiSel();
    renderKoleksiMeta();
  }
  // Pilihan program studi untuk fakultas terpilih; "Semua prodi" = dokumen tingkat fakultas.
  function renderProdiSel() {
    const ps = $("prodi-sel"), f = FAK.find((x) => x.slug === $("koleksi").value);
    ps.hidden = !f;
    if (!f) return;
    if (ps.dataset.fak !== f.slug) {
      ps.innerHTML = "";
      ["", ...f.prodi.map((p) => p.slug)].forEach((v) => { const o = el("option"); o.value = v; ps.appendChild(o); });
      ps.dataset.fak = f.slug;
      const cur = fakOf(current);
      ps.value = cur[0] === f && cur[1] ? cur[1].slug : "";
    }
    [...ps.options].forEach((o) => {
      const p = f.prodi.find((x) => x.slug === o.value);
      o.textContent = p ? withCount(`Prodi ${p.nama}`, nDocs(`prodi/${f.slug}/${p.slug}`))
        : withCount("Semua prodi (dokumen fakultas)", nDocs(`fakultas/${f.slug}`));
    });
  }
  function pickKoleksi() {
    const f = $("koleksi").value;
    renderProdiSel();
    const p = $("prodi-sel").value;
    current = f === "ugm" ? "ugm" : p ? `prodi/${f}/${p}` : `fakultas/${f}`;
    renderKoleksiMeta();
    loadDocs();
  }
  function renderKoleksiMeta() {
    const k = kolOf(current) || { n_documents: 0, n_chunks: 0, index_stale: false };
    $("koleksi-meta").textContent = `${k.n_documents} dokumen · ${k.n_chunks.toLocaleString("id-ID")} chunk`;
    const running = serverJobs.some((j) => j.kb === current && !j.finished);
    $("stale").hidden = !k.index_stale || running;
  }
  // Tujuan pindah: universitas, fakultas yang sama (tingkat fakultas) dan prodi-prodinya.
  function moveTargets() {
    const [f] = fakOf(current);
    if (!f) return FAK.map((x) => [`fakultas/${x.slug}`, x.label]);
    return [["ugm", "Universitas"], [`fakultas/${f.slug}`, `${f.label} (semua prodi)`],
      ...f.prodi.map((p) => [`prodi/${f.slug}/${p.slug}`, `Prodi ${p.nama}`])].filter(([v]) => v !== current);
  }
  function renderKategori() {
    const sel = $("kategori");
    sel.innerHTML = '<option value="" disabled selected>Pilih kategori</option>';
    Object.entries(KAT).forEach(([v, label]) => { const o = el("option"); o.value = v; o.textContent = label; sel.appendChild(o); });
  }

  // ------------------------------------------------------------ pilih berkas
  function addFiles(list) {
    for (const f of list) {
      const isPdf = f.type === "application/pdf" || /\.pdf$/i.test(f.name);
      const err = !isPdf ? "bukan PDF" : f.size > maxMb * 1048576 ? `lebih dari ${maxMb} MB` : "";
      if (picked.some((p) => p.file.name === f.name && p.file.size === f.size)) continue;
      picked.push({ file: f, err });
    }
    renderPicked();
  }
  function renderPicked() {
    const ul = $("picked");
    ul.innerHTML = "";
    picked.forEach((p, i) => {
      const li = el("li", "", `<span class="pdf">PDF</span><span class="n" title="${esc(p.file.name)}">${esc(p.file.name)}</span>` +
        `<span class="s"${p.err ? ' style="color:var(--err)"' : ""}>${p.err ? esc(p.err) : mb(p.file.size)}</span>`);
      const x = el("button", "icon", ICON_X);
      x.type = "button";
      x.setAttribute("aria-label", `Batalkan ${p.file.name}`);
      x.addEventListener("click", () => { picked.splice(i, 1); renderPicked(); });
      li.appendChild(x);
      ul.appendChild(li);
    });
    const ok = picked.filter((p) => !p.err).length;
    $("btn-upload").disabled = !ok;
    $("btn-upload").textContent = ok > 1 ? `Unggah dan proses ${ok} berkas` : "Unggah dan proses";
    $("judul-field").hidden = ok > 1;  // judul hanya untuk satu berkas
  }

  // ------------------------------------------------------------ unggah
  function xhrUpload(file, params, onProgress) {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", "/api/admin/unggah?" + new URLSearchParams(params));
      x.setRequestHeader("Authorization", `Bearer ${token}`);
      x.setRequestHeader("Content-Type", "application/pdf");
      x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      x.onload = () => {
        let d = {};
        try { d = JSON.parse(x.responseText); } catch (_) { /* abaikan */ }
        if (x.status === 401) logout("Token admin salah atau sudah diganti. Silakan masuk lagi.");
        if (x.status >= 200 && x.status < 300) resolve(d);
        else reject(new Error(d.detail || `HTTP ${x.status}`));
      };
      x.onerror = () => reject(new Error("Koneksi terputus saat mengunggah."));
      x.send(file);
    });
  }
  async function uploadAll() {
    const files = picked.filter((p) => !p.err).map((p) => p.file);
    if (!files.length) return;
    const kb = current, kategori = $("kategori").value, url = $("url").value.trim();
    const judul = files.length === 1 ? $("judul").value.trim() : "";
    picked = [];
    renderPicked();
    $("judul").value = "";
    $("url").value = "";
    $("files").value = "";
    for (const f of files) {
      const item = { id: `l${Date.now()}${Math.random()}`, name: f.name, kb, pct: 0, error: "" };
      local.unshift(item);
      renderJobs();
      try {
        const res = await xhrUpload(f, { kb, nama: f.name, judul, kategori, url }, (p) => { item.pct = p; renderJobs(); });
        local.splice(local.indexOf(item), 1);
        serverJobs.unshift(res.job);
        renderJobs();
        poll();
      } catch (e) {
        item.error = e.message;
        renderJobs();
        if (!token) return;
      }
    }
  }

  // ------------------------------------------------------------ proses
  function jobView(j) {
    // -> [kelas, teks status, persen (null = tak tentu, undefined = tanpa bar)]
    if (j.local) {
      if (j.error) return ["err", `Gagal mengunggah: ${j.error}`];
      return ["run", `Mengunggah… ${Math.round(j.pct * 100)}%`, j.pct];
    }
    const r = j.result || {};
    if (j.status === "gagal") return ["err", j.message || "Gagal"];
    if (j.status === "selesai") {
      if (j.kind === "unggah") {
        return ["ok", `Selesai: ${r.n_chunks} chunk dari ${r.n_pages} halaman${r.replaced ? " · menggantikan versi lama" : ""}`];
      }
      if (j.kind === "hapus") return ["ok", `Dihapus (${r.n_chunks_dihapus} chunk)`];
      if (j.kind === "pindah") return ["ok", `Dipindahkan ke ${kolLabel(r.ke)}`];
      if (j.kind === "salin") {
        const skip = Object.keys(r.dilewati || {}).length;
        return ["ok", `Disalin ke ${(r.ke || []).map(kolLabel).join(", ")}${skip ? ` · ${skip} dilewati (sudah ada)` : ""}`];
      }
      return ["ok", `Indeks dibangun ulang: ${(r.n_chunks_indeks || 0).toLocaleString("id-ID")} chunk`];
    }
    if (j.status === "embed" && j.total > 0) {
      return ["run", `Membuat embedding ${j.done.toLocaleString("id-ID")}/${j.total.toLocaleString("id-ID")} chunk`, j.done / j.total];
    }
    if (j.status === "embed") return ["run", "Menyusun indeks", null];
    return ["run", j.label, null];
  }
  function renderJobs() {
    const ul = $("jobs");
    const all = local.map((j) => ({ ...j, local: true })).concat(serverJobs);
    ul.innerHTML = "";
    $("jobs-empty").hidden = all.length > 0;
    all.forEach((j) => {
      const [cls, text, pct] = jobView(j);
      const li = el("li", `job ${cls}`,
        `<div class="job-top"><span class="job-name" title="${esc(j.name)}">${esc(j.name)}</span>` +
        `<span class="job-kb">${esc(kolLabel(j.kb))}</span></div><div class="job-status">${esc(text)}</div>`);
      if (pct !== undefined) {
        const bar = el("div", "bar" + (pct === null ? " indet" : ""), "<i></i>");
        if (pct !== null) bar.firstChild.style.width = `${Math.max(2, Math.round(pct * 100))}%`;
        li.appendChild(bar);
      }
      ul.appendChild(li);
    });
    renderKoleksiMeta();
  }
  async function poll() {
    clearTimeout(pollTimer);
    if (!token) return;
    try {
      const data = await api("/api/admin/tugas");
      serverJobs = data.jobs || [];
      setKoleksi(data.koleksi || KOL);
      let refresh = false;
      serverJobs.forEach((j) => {
        if (j.finished && !seenDone.has(j.id)) {
          seenDone.add(j.id);
          const ke = (j.result || {}).ke;
          if (j.kb === current || ke === current || (Array.isArray(ke) && ke.includes(current))) refresh = true;
        }
      });
      renderJobs();
      if (refresh) loadDocs();
    } catch (_) { if (!token) return; }
    if (serverJobs.some((j) => !j.finished)) pollTimer = setTimeout(poll, 1500);
  }

  // ------------------------------------------------------------ dokumen
  async function loadDocs() {
    const kb = current;
    let data;
    try { data = await api(`/api/admin/dokumen?kb=${encodeURIComponent(kb)}`); } catch (e) {
      $("docs-body").innerHTML = `<tr><td colspan="6"><p class="note err">${esc(e.message)}</p></td></tr>`;
      return;
    }
    if (kb !== current) return;
    const body = $("docs-body");
    body.innerHTML = "";
    $("docs-empty").hidden = data.documents.length > 0;
    data.documents.forEach((d) => {
      const href = d.has_pdf ? `/api/dokumen/${d.id}/pdf?kb=${encodeURIComponent(kb)}` : d.source_url;
      let host = "";
      try { host = d.source_url ? new URL(d.source_url).host : ""; } catch (_) { /* abaikan */ }
      const tr = el("tr", "",
        `<td class="t">${href ? `<a href="${esc(href)}" target="_blank" rel="noopener">${esc(d.title)}</a>` : esc(d.title)}` +
        `${host ? `<small>${esc(host)}</small>` : ""}</td>` +
        `<td>${d.category ? `<span class="cat">${esc(KAT[d.category] || d.category)}</span>` : ""}</td>` +
        `<td class="num">${d.n_pages ?? ""}</td><td class="num">${(d.n_chunks || 0).toLocaleString("id-ID")}</td>` +
        `<td class="d">${d.added_at ? esc(new Date(d.added_at).toLocaleDateString("id-ID", { day: "numeric", month: "short", year: "numeric" })) : ""}</td>`);
      const td = el("td", "act");
      const cp = el("button", "mini", "Salin…");
      cp.type = "button";
      cp.title = "Salin ke koleksi lain, mis. panduan departemen ke tiap prodinya";
      cp.setAttribute("aria-label", `Salin ${d.title}`);
      cp.addEventListener("click", () => openCopy(d));
      td.appendChild(cp);
      const mv = el("select", "move");
      mv.setAttribute("aria-label", `Pindahkan ${d.title}`);
      mv.title = "Pindahkan ke koleksi lain, mis. ke program studinya";
      [["", "Pindahkan…"], ...moveTargets()].forEach(([v, label]) => { const o = el("option"); o.value = v; o.textContent = label; mv.appendChild(o); });
      mv.addEventListener("change", () => moveDoc(d, mv));
      td.appendChild(mv);
      const del = el("button", "icon del", ICON_DEL);
      del.type = "button";
      del.title = "Hapus dokumen";
      del.setAttribute("aria-label", `Hapus ${d.title}`);
      del.addEventListener("click", () => removeDoc(d, del));
      td.appendChild(del);
      tr.appendChild(td);
      body.appendChild(tr);
    });
  }
  async function removeDoc(d, btn) {
    if (!confirm(`Hapus "${d.title}" dari ${kolLabel(current)}?\n\nDokumen, berkas PDF, dan ${d.n_chunks} chunk-nya dihapus permanen.`)) return;
    btn.disabled = true;
    try {
      const res = await api(`/api/admin/dokumen/${d.id}?kb=${encodeURIComponent(current)}`, { method: "DELETE" });
      serverJobs.unshift(res.job);
      renderJobs();
      poll();
    } catch (e) {
      btn.disabled = false;
      alert(`Gagal menghapus: ${e.message}`);
    }
  }

  // Salin ke satu atau beberapa koleksi sekaligus (satu tugas latar).
  let copyDoc = null;
  function openCopy(d) {
    copyDoc = d;
    $("copy-title").textContent = d.title;
    const ul = $("copy-list");
    ul.innerHTML = "";
    moveTargets().forEach(([v, label]) => {
      ul.appendChild(el("li", "", `<label><input type="checkbox" value="${esc(v)}"><span>${esc(label)}</span></label>`));
    });
    $("copy-ok").disabled = true;
    $("copy-dlg").showModal();
  }
  async function copyDocTo() {
    const ke = [...$("copy-list").querySelectorAll("input:checked")].map((i) => i.value);
    if (!ke.length || !copyDoc) return;
    $("copy-ok").disabled = true;
    try {
      const qs = new URLSearchParams([["kb", current], ...ke.map((k) => ["ke", k])]);
      const res = await api(`/api/admin/salin/${copyDoc.id}?${qs}`, { method: "POST" });
      $("copy-dlg").close();
      serverJobs.unshift(res.job);
      renderJobs();
      poll();
    } catch (e) {
      $("copy-ok").disabled = false;
      alert(`Gagal menyalin: ${e.message}`);
    }
  }

  async function moveDoc(d, sel) {
    const to = sel.value;
    if (!to) return;
    if (!confirm(`Pindahkan "${d.title}" dari ${kolLabel(current)} ke ${kolLabel(to)}?\n\nIndeks kedua koleksi dibangun ulang.`)) {
      sel.value = "";
      return;
    }
    sel.disabled = true;
    try {
      const res = await api(`/api/admin/pindah/${d.id}?kb=${encodeURIComponent(current)}&ke=${encodeURIComponent(to)}`, { method: "POST" });
      serverJobs.unshift(res.job);
      renderJobs();
      poll();
    } catch (e) {
      sel.disabled = false;
      sel.value = "";
      alert(`Gagal memindahkan: ${e.message}`);
    }
  }

  // ------------------------------------------------------------ event
  $("login-form").addEventListener("submit", (e) => { e.preventDefault(); login($("token").value.trim()); });
  $("btn-logout").addEventListener("click", () => logout(""));
  $("koleksi").addEventListener("change", pickKoleksi);
  $("prodi-sel").addEventListener("change", pickKoleksi);
  $("copy-list").addEventListener("change", () => { $("copy-ok").disabled = !$("copy-list").querySelector("input:checked"); });
  $("copy-ok").addEventListener("click", copyDocTo);
  $("files").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  $("up-form").addEventListener("submit", (e) => { e.preventDefault(); uploadAll(); });
  $("btn-reindex").addEventListener("click", async () => {
    try {
      const res = await api(`/api/admin/indeks?kb=${encodeURIComponent(current)}`, { method: "POST" });
      serverJobs.unshift(res.job);
      renderJobs();
      poll();
    } catch (e) { alert(e.message); }
  });
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); addFiles(e.dataTransfer.files); });
  // Berkas yang dijatuhkan di luar kotak jangan sampai membuka PDF di tab ini.
  ["dragover", "drop"].forEach((t) => document.addEventListener(t, (e) => e.preventDefault()));

  if (token) login(token); else showLogin("");
})();
