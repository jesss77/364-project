import { initializeApp } from "https://www.gstatic.com/firebasejs/11.0.2/firebase-app.js";
import {
  getAuth, GoogleAuthProvider, onAuthStateChanged, signInWithPopup, signInWithRedirect, signOut,
} from "https://www.gstatic.com/firebasejs/11.0.2/firebase-auth.js";
import {
  getFirestore, collection, doc, setDoc, getDocs, deleteDoc, query, orderBy, limit, serverTimestamp, Timestamp,
} from "https://www.gstatic.com/firebasejs/11.0.2/firebase-firestore.js";
import { firebaseConfig, defaultApiUrl } from "./config.js";
import { render, clock, $ } from "./charts.js";

const firebase = initializeApp(firebaseConfig);
const auth = getAuth(firebase);
const db = getFirestore(firebase);

const store = {
  get(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch {} },
};

let user = null;
let session = null;
let pollTimer = null;
let lastState = null;
let lastSaved = 0;
let modelsCache = null;
let detailSession = null;

const apiUrl = () => ($("api-url").value.trim() || defaultApiUrl).replace(/\/+$/, "");

async function api(path, options = {}) {
  const response = await fetch(apiUrl() + path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch {}
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json();
}

function show(view) {
  for (const name of ["live", "history"]) {
    $(`${name}-view`).classList.toggle("hidden", name !== view);
  }
  for (const button of $("nav").querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.view === view);
    if (button.dataset.view === view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (view === "history") loadHistory();
  else redraw();
}

$("nav").addEventListener("click", (event) => {
  const view = event.target.closest("button[data-view]")?.dataset.view;
  if (view) show(view);
});

$("sign-in").addEventListener("click", async () => {
  $("login-error").textContent = "";
  const provider = new GoogleAuthProvider();
  try {
    await signInWithPopup(auth, provider);
  } catch (error) {
    if (error.code === "auth/popup-blocked") return signInWithRedirect(auth, provider);
    if (error.code !== "auth/popup-closed-by-user") $("login-error").textContent = error.message;
  }
});

$("sign-out").addEventListener("click", () => signOut(auth));

onAuthStateChanged(auth, (current) => {
  const changedUser = user?.uid !== current?.uid;
  user = current;
  $("auth-loading").classList.add("hidden");
  if (changedUser) {
    clearTimeout(pollTimer);
    session = null;
    lastState = null;
    detailSession = null;
    history = [];
    selectedIds.clear();
    selecting = false;
    pendingDelete = [];
    deletionOwner = null;
    resetLive();
    $("dashboard").classList.add("hidden");
    $("duration").classList.add("hidden");
    $("session-placeholder").classList.remove("hidden");
    if ($("delete-dialog").open) $("delete-dialog").close();
  }
  $("login-view").classList.toggle("hidden", !!user);
  $("nav").classList.toggle("hidden", !user);
  $("user").classList.toggle("hidden", !user);
  if (!user) {
    $("live-view").classList.add("hidden");
    $("history-view").classList.add("hidden");
    return;
  }
  $("user-name").textContent = user.displayName || user.email;
  $("avatar").src = user.photoURL || "";
  $("avatar").hidden = !user.photoURL;
  show("live");
  loadModels();
});

async function loadModels() {
  $("api-url").value = store.get("apiUrl", defaultApiUrl);
  $("setup-msg").textContent = "Connecting to the model server…";
  $("setup-msg").classList.remove("error");
  $("start").disabled = true;
  try {
    const models = await api("/models");
    modelsCache = models;
    delete $("start").dataset.retry;
    $("gesture-run").innerHTML = models.gesture.map((m) => {
      const parts = [m.lookahead_seconds != null ? `${m.lookahead_seconds}s look-ahead` : null].filter(Boolean);
      return `<option value="${escapeHTML(m.run)}">${escapeHTML(modelName(m.run))} (${escapeHTML(parts.join(", "))})</option>`;
    }).join("");
    $("gesture-run").value = store.get("gestureRun", models.default_gesture);
    if (!$("gesture-run").value) $("gesture-run").value = models.default_gesture;
    $("profile").innerHTML = models.profiles.map((p) => `<option>${escapeHTML(p)}</option>`).join("");
    $("profile").value = store.get("profile", "sensor_logger");
    const watchSupported = models.sensor_sources?.includes("watch");
    $("sensor-source").querySelector('[value="watch"]').disabled = !watchSupported;
    $("sensor-source").value = watchSupported ? store.get("sensorSource", "watch") : "phone";
    if (!$("sensor-source").value) $("sensor-source").value = watchSupported ? "watch" : "phone";
    $("axes").value = store.get("axes", "x,y,z");
    $("meal-on").checked = store.get("mealOn", "0") === "1";
    $("meal-on").dataset.run = models.default_meal || "";
    updateHint(models);
    updateDeviceHint();
    $("gesture-run").onchange = () => updateHint(models);
    $("setup-msg").textContent = "Server ready. Reconnecting after inactivity may take up to a minute.";
    $("start").disabled = false;
  } catch (error) {
    $("setup-msg").textContent = `Model server not reachable (${error.message}). Check the URL and press Start to retry.`;
    $("setup-msg").classList.add("error");
    $("start").disabled = false;
    $("start").dataset.retry = "1";
  }
}

function updateHint(models) {
  const m = models.gesture.find((item) => item.run === $("gesture-run").value);
  $("gesture-hint").textContent = !m ? "" : `${m.lookahead_seconds ?? 0} s of future sensor data required.`;
}

$("start").addEventListener("click", async () => {
  if ($("start").dataset.retry) {
    delete $("start").dataset.retry;
    store.set("apiUrl", apiUrl());
    return loadModels();
  }
  store.set("apiUrl", apiUrl());
  store.set("gestureRun", $("gesture-run").value);
  store.set("profile", $("profile").value);
  store.set("sensorSource", $("sensor-source").value);
  store.set("axes", $("axes").value);
  store.set("mealOn", $("meal-on").checked ? "1" : "0");
  $("start").disabled = true;
  $("setup-msg").textContent = "Starting…";
  $("setup-msg").classList.remove("error");
  try {
    const created = await api("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        gesture_run: $("gesture-run").value,
        meal_run: $("meal-on").checked ? $("meal-on").dataset.run || null : null,
        profile: $("profile").value,
        sensor_source: $("sensor-source").value,
        axes: $("axes").value.trim() || "x,y,z",
      }),
    });
    session = { ...created, startedAt: new Date(), saved: false, finishing: false };
    $("session-rail").classList.remove("hidden");
    $("session-placeholder").classList.add("hidden");
    $("duration").classList.remove("hidden");
    $("sign-out").disabled = true;
    $("connect-panel").open = true;
    $("live-title").textContent = "Live session";
    $("session-intro").textContent = "Connect Sensor Logger using the session URL below.";
    updateRail(created.info);
    render({ info: created.info, time: 0, counts: {bite: 0, sip: 0}, events: [] });

    const watch = created.info.sensor_source === "watch";
    $("connect-title").textContent = watch ? "Connect Apple Watch via iPhone" : "Connect your phone";
    $("phone-status-text").textContent = watch ? "Waiting for watch data" : "Waiting for phone data";
    $("connect-steps").innerHTML = watch
      ? `<li>Open Sensor Logger on the paired iPhone and Apple Watch. Enable Wrist Motion on the iPhone.</li>
         <li>On the iPhone, enable HTTP Push and paste this session URL.</li>
         <li>Turn on Standardise Units &amp; Frames. Wear the watch on your eating wrist.</li>
         <li>Start recording from the iPhone with the watch connected. Move the watch and check the graphs.</li>`
      : `<li>Open Sensor Logger and turn on Accelerometer, Gravity and Gyroscope.</li>
         <li>Enable HTTP Push and paste this session URL.</li>
         <li>Turn on Standardise Units &amp; Frames. Strap the phone to your eating wrist.</li>
         <li>Start recording and check the graphs.</li>`;
    $("setup-panel").classList.add("hidden");
    $("connect-panel").classList.remove("hidden");
    $("dashboard").classList.remove("hidden");
    $("push-url").textContent = created.push_url;
    $("qr").innerHTML = "";
    if (window.QRCode) new QRCode($("qr"), { text: created.push_url, width: 144, height: 144 });
    $("live-msg").textContent = "";
    $("stop").disabled = false;
    lastState = null;
    lastSaved = Date.now();
    poll();
  } catch (error) {
    $("setup-msg").textContent = `Could not start: ${error.message}`;
    $("setup-msg").classList.add("error");
  } finally {
    $("start").disabled = false;
  }
});

$("copy-url").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("push-url").textContent);
    $("copy-url").textContent = "Copied";
    setTimeout(() => ($("copy-url").textContent = "Copy"), 1500);
  } catch { $("live-msg").textContent = "Could not copy automatically. Select and copy the full URL above."; }
});

$("replay-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file || !session || session.finishing) return;
  const form = new FormData();
  form.append("file", file);
  $("live-msg").textContent = `Uploading ${file.name}…`;
  try {
    await api(`/sessions/${session.id}/replay?speed=4`, { method: "POST", body: form });
    session.source = `replay ${file.name}`;
    $("live-msg").textContent = `Replaying ${file.name} at 4× speed.`;
  } catch (error) {
    $("live-msg").textContent = `Replay failed: ${error.message}`;
  }
  event.target.value = "";
});

function phoneStatus(state) {
  const c = state.connection || {};
  const watch = state.info?.sensor_source === "watch";
  const device = watch ? "Watch" : "Phone";
  const pill = $("phone-status");
  pill.classList.remove("live", "lost", "done");
  let text = `Waiting for ${device.toLowerCase()} data`;
  if (state.finished) { pill.classList.add("done"); text = "Finished"; }
  else if (c.replaying) { pill.classList.add("live"); text = "Replaying file"; }
  else if (c.seconds_since_message != null && c.seconds_since_message < 5) {
    pill.classList.add("live");
    text = state.signals && state.signals.acc.length
      ? `${device} streaming` : `Connected, waiting for ${device.toLowerCase()} data`;
  } else if (c.messages) { pill.classList.add("lost"); text = `No data for ${Math.round(c.seconds_since_message)} s`; }
  $("phone-status-text").textContent = text;
  if (session && !session.connectionConfirmed && state.signals?.acc?.length && !c.error) {
    session.connectionConfirmed = true;
    $("connect-panel").open = false;
    $("session-intro").textContent = "Follow live scores and movements. Recorded events appear below.";
  }
  const needed = watch ? ["wrist motion"] : ["accelerometer", "gravity", "gyroscope"];
  const missing = needed.filter((s) => c.sensors?.length && !c.sensors.includes(s));
  if (missing.length && !state.finished && !c.replaying) {
    $("live-msg").textContent = `Waiting for ${missing.join(", ")}. Check the selected sensors and watch connection in Sensor Logger.`;
    $("live-msg").dataset.sensorWarning = "1";
  } else if ($("live-msg").dataset.sensorWarning) {
    $("live-msg").textContent = "";
    delete $("live-msg").dataset.sensorWarning;
  }
  if (c.error) $("live-msg").textContent = `Input error: ${c.error}`;
}

async function poll() {
  clearTimeout(pollTimer);
  const current = session;
  if (!current || current.finishing) return;
  try {
    const state = await api(`/sessions/${current.id}/state`);
    if (session !== current || current.finishing) return;
    current.failures = 0;
    lastState = state;
    render(state);
    phoneStatus(state);
    if (state.time > 0 && Date.now() - lastSaved > 30000) {
      lastSaved = Date.now();
      saveSession(state, false).catch(() => {});
    }
    if (state.finished && !current.saved) return finishSession(false);
  } catch (error) {
    if (session !== current || current.finishing) return;
    current.failures = (current.failures || 0) + 1;
    if (String(error.message).startsWith("404")) {
      const message = "This session expired or the server restarted. Start a new session and update Sensor Logger's URL.";
      if (lastState && lastState.time > 0) await saveSession(lastState, true).catch(() => {});
      resetLive();
      $("setup-msg").textContent = message;
      return;
    }
    if (current.failures > 3) {
      $("phone-status-text").textContent = "Server unreachable, retrying";
      $("phone-status").classList.remove("live");
      $("phone-status").classList.add("lost");
    }
  }
  if (session === current && !current.finishing) pollTimer = setTimeout(poll, 500);
}

function summarize(state) {
  const events = (state.all_events || state.events || []).filter((e) => e.type === "bite" || e.type === "sip");
  return {
    events: events.slice(-3000).map((e) => ({ type: e.type, start: +e.start.toFixed(2), end: +e.end.toFixed(2) })),
    meals: (state.meals_found || []).map((m) => ({ start: m.start, end: m.end })),
  };
}

async function saveSession(state, final) {
  if (!user || !session || !state) return;
  const current = session;
  const uid = user.uid;
  const info = state.info || {};
  const { events, meals } = summarize(state);
  const payload = {
    startedAt: Timestamp.fromDate(session.startedAt),
    updatedAt: serverTimestamp(),
    finished: !!final,
    durationSeconds: Math.round(state.time || 0),
    bites: state.counts?.bite || 0,
    sips: state.counts?.sip || 0,
    bitesPerMinute: state.speed?.bites_per_minute ?? null,
    medianSecondsBetweenBites: state.speed?.median_seconds_between_bites ?? null,
    mealsDetected: meals.length,
    inMealAtEnd: !!state.meal?.in_meal,
    gestureModel: info.gesture_model || null,
    mealModel: info.meal_model || null,
    profile: info.profile || null,
    axes: info.axes || null,
    source: session.source || info.source || "phone push",
    sensorSource: info.sensor_source || "phone",
    events,
    meals,
  };
  // Serialize autosaves and the final save so an earlier autosave cannot
  // overwrite the completed recording with an unfinished summary.
  current.saveQueue = (current.saveQueue || Promise.resolve()).catch(() => {}).then(
    () => setDoc(doc(db, "users", uid, "sessions", current.id), payload, { merge: true }),
  );
  await current.saveQueue;
}

async function finishSession(callStop) {
  const current = session;
  if (!current || current.finishing) return;
  current.finishing = true;
  clearTimeout(pollTimer);
  $("stop").disabled = true;
  $("live-msg").textContent = "Saving…";
  try {
    const state = callStop
      ? await api(`/sessions/${session.id}/stop`, { method: "POST" })
      : await api(`/sessions/${session.id}/state?full=true`);
    if (session !== current) return;
    lastState = state;
    render(state);
    phoneStatus(state);
    if (state.time > 0) {
      await saveSession(state, true);
      session.saved = true;
      $("live-msg").textContent = `Saved to your history: ${state.counts.bite} bites, ${state.counts.sip} sips in ${clock(state.time)}.`;
    } else {
      $("live-msg").textContent = "No sensor data arrived, nothing to save.";
    }
  } catch (error) {
    $("live-msg").textContent = `Could not save: ${error.message}`;
    current.finishing = false;
    $("stop").disabled = false;
    return;
  }
  clearTimeout(pollTimer);
  const message = $("live-msg").textContent;
  resetLive();
  $("setup-msg").textContent = message;
  $("live-title").textContent = "Session complete";
  $("session-intro").textContent = "Review the final counts, or start another recording.";
}

function resetLive() {
  clearTimeout(pollTimer);
  session = null;
  $("setup-panel").classList.remove("hidden");
  $("session-rail").classList.add("hidden");
  $("connect-panel").classList.add("hidden");
  $("sign-out").disabled = false;
}

$("stop").addEventListener("click", () => session && finishSession(true));

window.addEventListener("resize", redraw);
window.addEventListener("themechange", redraw);
window.addEventListener("beforeunload", (event) => {
  if (session && lastState && lastState.time > 0 && !session.saved) {
    saveSession(lastState, false).catch(() => {});
    event.preventDefault();
  }
});



function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function modelName(run) {
  const name = String(run || "");
  let label;
  if (name.includes("cnn_gru")) label = "CNN-GRU";
  else if (name.includes("transformer")) label = "Transformer";
  else if (name.includes("causal")) label = "Causal CNN";
  else if (name.includes("clemson")) label = "Meal CNN";
  else if (name.includes("cnn")) label = "Dilated CNN";
  else return name;
  if (name.includes("_noise_mild")) label += " + mild noise";
  else if (name.includes("_noise")) label += " + noise";
  const degrees = name.match(/rot(\d+)/)?.[1];
  return degrees ? `${label} (${degrees}° rotation)` : label;
}
function updateDeviceHint() {
  const watch = $("sensor-source").value === "watch";
  if (watch) $("profile").value = "sensor_logger";
  $("profile").disabled = watch;
  $("device-hint").textContent = watch
    ? "Uses Wrist Motion from the watch, forwarded by its paired iPhone."
    : (modelsCache?.sensor_sources?.includes("watch")
      ? "Secure the phone to the wrist you use to eat."
      : "This server does not advertise watch support. Use a watch-enabled server for Apple Watch.");
}
function updateRail(info = {}) {
  const watch = info.sensor_source === "watch";
  $("rail-device").textContent = watch ? "Apple Watch" : "Phone";
  $("device-icon").dataset.device = watch ? "watch" : "phone";
  $("rail-model").textContent = modelName(info.gesture_model);
  $("rail-lookahead").textContent = `${info.lookahead ?? 0} second${info.lookahead === 1 ? "" : "s"}`;
  $("rail-meal").textContent = info.meal_model ? "On (first estimate after 6 min)" : "Off";
}
function redraw() {
  if (lastState && !$("live-view").classList.contains("hidden")) render(lastState);
  if (detailSession && !$("history-view").classList.contains("hidden") && !$("detail").classList.contains("hidden")) drawDetail(detailSession);
}

$("sensor-source").addEventListener("change", updateDeviceHint);
$("reload-models").addEventListener("click", () => {
  store.set("apiUrl", apiUrl());
  loadModels();
});
const chartViews = ['overview', 'scores', 'motion'];
function showChart(name, focus = false) {
  const overview = name === 'overview';
  $("motion-view").hidden = name === 'scores';
  $("score-view").hidden = name === 'motion';
  $("model-output-heading").hidden = !overview;
  document.querySelector('.chart-section').classList.toggle('overview', overview);
  $("chart-title").textContent = overview ? 'Live charts' : name === 'motion' ? 'Wrist movement' : 'Model output';
  for (const view of chartViews) {
    const button = $(view + '-tab'), selected = view === name;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (focus && selected) button.focus();
  }
  for (const panel of ['motion-view', 'score-view']) $(panel).setAttribute('aria-labelledby', name + '-tab');
  redraw();
}
for (const view of chartViews) $(view + '-tab').addEventListener('click', () => showChart(view));
$("chart-tabs").addEventListener('keydown', event => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
  event.preventDefault();
  const active = chartViews.findIndex(view => $(view + '-tab').getAttribute('aria-selected') === 'true');
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? chartViews.length - 1
    : (active + (event.key === 'ArrowRight' ? 1 : -1) + chartViews.length) % chartViews.length;
  showChart(chartViews[next], true);
});

let history = [];
let selecting = false;
const selectedIds = new Set();
let pendingDelete = [];
let deletionOwner = null;
const numeric = value => Number.isFinite(Number(value)) ? Number(value) : 0;

function recordingDate(item) {
  const date = item.startedAt?.toDate?.();
  return date instanceof Date && Number.isFinite(+date) ? date.toLocaleString() : "Saved recording";
}

async function loadHistory() {
  if (!user) return;
  const uid = user.uid;
  $("detail").classList.add("hidden");
  detailSession = null;
  $("history-msg").textContent = "";
  $("history-rows").innerHTML = '<tr><td colspan="8" class="empty">Loading recordings…</td></tr>';
  try {
    const snap = await getDocs(query(collection(db, "users", uid, "sessions"), orderBy("startedAt", "desc"), limit(200)));
    if (user?.uid !== uid) return;
    history = snap.docs.map(d => ({ ...d.data(), id: d.id }));
    const available = new Set(history.map(item => item.id));
    for (const id of selectedIds) if (!available.has(id)) selectedIds.delete(id);
    renderHistory();
  } catch (error) {
    $("history-rows").innerHTML = '<tr><td colspan="8" class="empty">Recordings could not be loaded.</td></tr>';
    $("history-msg").textContent = `Could not load history: ${error.message}. Open History again to retry.`;
  }
}

function renderHistory() {
  $("history-count").textContent = history.length ? `${history.length} saved recording${history.length === 1 ? "" : "s"}` : "Your saved recordings will appear here.";
  $("history-rows").innerHTML = history.length ? history.map((item, index) => {
    const selected = selectedIds.has(item.id);
    const device = item.sensorSource === "watch" ? "Apple Watch" : "Phone";
    const rate = item.bitesPerMinute == null ? "—" : numeric(item.bitesPerMinute).toFixed(1);
    return `<tr class="row"><td><div class="recording-label"><input type="checkbox" class="history-select ${selecting ? "" : "hidden"}" data-select="${index}" aria-label="Select recording from ${escapeHTML(recordingDate(item))}" ${selected ? "checked" : ""}><button type="button" class="recording-button" data-open="${index}">${escapeHTML(recordingDate(item))}</button></div>${item.finished ? "" : '<span class="sub">Unfinished recording</span>'}</td>`
      + `<td>${clock(numeric(item.durationSeconds))}</td><td>${numeric(item.bites)}</td><td>${numeric(item.sips)}</td><td>${rate}</td><td>${numeric(item.mealsDetected)}</td>`
      + `<td class="model-info">${device}<br>${escapeHTML(modelName(item.gestureModel))}</td><td><button type="button" class="btn quiet danger small" data-delete="${index}" aria-label="Delete recording from ${escapeHTML(recordingDate(item))}">Delete</button></td></tr>`;
  }).join("") : '<tr><td colspan="8" class="empty">No recordings yet. Start one from Live session.</td></tr>';

  const total = key => history.reduce((sum, item) => sum + numeric(item[key]), 0);
  const minutes = total("durationSeconds") / 60;
  const rates = history.filter(item => item.bitesPerMinute != null && Number.isFinite(Number(item.bitesPerMinute)));
  const tile = (label, value, note) => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="note">${note}</div></div>`;
  $("totals").innerHTML = history.length ? tile("Recordings", history.length, "saved")
    + tile("Recorded time", minutes < 60 ? `${Math.round(minutes)}m` : `${(minutes/60).toFixed(1)}h`, "all recordings")
    + tile("Bites", total("bites"), "detected") + tile("Sips", total("sips"), "detected")
    + tile("Average pace", rates.length ? (rates.reduce((sum, item) => sum + numeric(item.bitesPerMinute), 0) / rates.length).toFixed(1) : "—", "bites per minute") : "";
  updateSelection();
}

function updateSelection() {
  $("selection-actions").classList.toggle("hidden", !selecting);
  $("select-sessions").textContent = selecting ? "Done selecting" : "Select sessions";
  $("select-sessions").setAttribute("aria-pressed", String(selecting));
  $("selection-count").textContent = `${selectedIds.size} selected`;
  $("delete-selected").disabled = !selectedIds.size;
  $("select-all").checked = history.length > 0 && selectedIds.size === history.length;
  $("select-all").indeterminate = selectedIds.size > 0 && selectedIds.size < history.length;
}

$("select-sessions").addEventListener("click", () => {
  selecting = !selecting;
  if (!selecting) selectedIds.clear();
  renderHistory();
});
$("select-all").addEventListener("change", event => {
  selectedIds.clear();
  if (event.target.checked) for (const item of history) selectedIds.add(item.id);
  renderHistory();
});
$("history-rows").addEventListener("change", event => {
  const index = event.target.dataset.select;
  if (index == null || !history[+index]) return;
  const id = history[+index].id;
  if (event.target.checked) selectedIds.add(id); else selectedIds.delete(id);
  updateSelection();
});
$("history-rows").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.delete != null) requestDelete([history[+button.dataset.delete]]);
  else if (button.dataset.open != null) showDetail(history[+button.dataset.open]);
});
$("delete-selected").addEventListener("click", () => requestDelete(history.filter(item => selectedIds.has(item.id))));

function requestDelete(items) {
  if (!user || !items.length || items.some(item => !item)) return;
  pendingDelete = items;
  deletionOwner = user.uid;
  const many = items.length > 1;
  $("delete-title").textContent = many ? `Delete ${items.length} recordings?` : "Delete this recording?";
  $("delete-description").textContent = "This permanently removes the saved summaries and events from your history. The original Sensor Logger recordings on your phone are separate.";
  $("delete-confirm").textContent = many ? "Delete recordings" : "Delete recording";
  $("delete-cancel").textContent = many ? "Keep recordings" : "Keep recording";
  $("delete-error").textContent = "";
  $("delete-confirm").disabled = false;
  $("delete-cancel").disabled = false;
  $("delete-dialog").showModal();
  $("delete-cancel").focus();
}
$("delete-cancel").addEventListener("click", () => $("delete-dialog").close());
$("delete-dialog").addEventListener("cancel", event => { if ($("delete-confirm").disabled) event.preventDefault(); });
$("delete-confirm").addEventListener("click", async () => {
  if (!user || user.uid !== deletionOwner || $("delete-confirm").disabled) return;
  const uid = user.uid;
  const items = pendingDelete.slice();
  $("delete-confirm").disabled = true;
  $("delete-cancel").disabled = true;
  $("delete-error").textContent = "";
  const results = await Promise.allSettled(items.map(item => deleteDoc(doc(db, "users", uid, "sessions", item.id))));
  if (user?.uid !== uid) return;
  const removed = new Set(items.filter((_, index) => results[index].status === "fulfilled").map(item => item.id));
  history = history.filter(item => !removed.has(item.id));
  for (const id of removed) selectedIds.delete(id);
  if (detailSession && removed.has(detailSession.id)) { detailSession = null; $("detail").classList.add("hidden"); }
  renderHistory();
  pendingDelete = items.filter(item => !removed.has(item.id));
  if (!pendingDelete.length) $("delete-dialog").close();
  else {
    const rejected = results.find(result => result.status === "rejected");
    $("delete-error").textContent = `${pendingDelete.length} recording(s) could not be deleted: ${rejected.reason?.message || "please retry"}.`;
    $("delete-confirm").disabled = false;
    $("delete-cancel").disabled = false;
    $("delete-confirm").textContent = "Retry deletion";
  }
});

function showDetail(item) {
  if (!item) return;
  detailSession = item;
  $("detail").classList.remove("hidden");
  $("detail-title").textContent = recordingDate(item);
  $("detail-description").textContent = `${numeric(item.bites)} bites · ${numeric(item.sips)} sips · ${clock(numeric(item.durationSeconds))} · ${modelName(item.gestureModel)}${item.axes ? ` · axes ${item.axes}` : ""}`;
  drawDetail(item);
  $("detail").scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
}
$("close-detail").addEventListener("click", () => { detailSession = null; $("detail").classList.add("hidden"); });
function drawDetail(item) {
  const canvas = $("timeline"), ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const span = Math.max(numeric(item.durationSeconds), 1);
  const styles = getComputedStyle(document.documentElement), color = name => styles.getPropertyValue(name).trim();
  ctx.fillStyle = color("--grid"); ctx.fillRect(0, 20, width, 30);
  for (const meal of item.meals || []) { ctx.fillStyle = color("--eating-soft"); ctx.fillRect(meal.start/span*width, 14, Math.max((meal.end-meal.start)/span*width, 2), 42); }
  for (const event of item.events || []) { ctx.fillStyle = color(event.type === "bite" ? "--eating" : "--drinking"); ctx.fillRect(event.start/span*width, event.type === "bite" ? 20 : 35, Math.max((event.end-event.start)/span*width, 2), 15); }
  ctx.fillStyle = color("--faint"); ctx.font = `11px ${color("--mono")}`; ctx.fillText("0:00", 2, 66); ctx.textAlign = "right"; ctx.fillText(clock(span), width-2, 66);
  $("detail-log").innerHTML = (item.events || []).slice().reverse().map(event => `<li><span class="t">${clock(event.start)}</span><span class="tag ${event.type === "bite" ? "bite" : "sip"}">${event.type === "bite" ? "bite" : "sip"}</span><span class="d">${Math.max(0,numeric(event.end)-numeric(event.start)).toFixed(1)} s</span></li>`).join("") || '<li class="empty">No bites or sips in this recording.</li>';
}
