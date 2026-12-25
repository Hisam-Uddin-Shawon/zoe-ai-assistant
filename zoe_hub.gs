/**
 * Zoe Hub — every Zoe shares its learning here and finds new versions.
 *
 * Runs free in the owner's Google account (Google Apps Script).
 * Data lives in the owner's Google Drive, in a folder named "Zoe Hub" (it can be moved anywhere in My Drive):
 *     hub/<id>.json          one file per person: only sanitized, shareable learning
 *     installer/Zoe-Setup-x.y.z.exe   the newest installer (others download it from here)
 *     _admin.json            the owner's rules: blocked people, removed items, review mode
 *
 * v3: 📱 Phone — the phone page (…/exec?app=phone) and a private mailbox between each person's phone and PC.
 *     Messages are encrypted on the phone and the PC with a key only they have; the hub only sees scrambled
 *     text, keeps it in a short-lived cache (at most 6 hours) and never in Drive.
 *
 * Deploy: Deploy → New deployment → Web app → Execute as: Me → Who has access: Anyone.
 * Updating this code later: Deploy → Manage deployments → ✏️ → Version: New version → Deploy (the URL stays the same).
 */

const ROOT_NAME = 'Zoe Hub';
const HUB_VERSION = 3;
const MAX_PERSON_BYTES = 5 * 1024 * 1024;   // one person's shared learning
const MAX_REPLY_BYTES = 8 * 1024 * 1024;    // one pull reply
const ALLOWED_FILES = ['profile.json', 'examples.csv', 'skills.json', 'routines.json', 'memory.jsonl'];
const KINDS = ['examples', 'skills', 'routines', 'memory'];

function doGet(e) {
  const p = (e && e.parameter) || {};
  if (p.app === 'phone') {
    return HtmlService.createHtmlOutput(PHONE_HTML)
      .setTitle('Zoe')
      .addMetaTag('viewport', 'width=device-width, initial-scale=1, maximum-scale=1')
      .addMetaTag('mobile-web-app-capable', 'yes')
      .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.DEFAULT);
  }
  return handle_(p);
}

/** The phone page calls this through google.script.run. */
function phoneApi(req) {
  return phone_(req || {}, true);
}

function doPost(e) {
  let body = {};
  try {
    body = JSON.parse((e && e.postData && e.postData.contents) || '{}');
  } catch (err) {
    return out_({ok: false, error: 'bad request'});
  }
  return handle_(body);
}

function handle_(req) {
  try {
    const action = req.action || 'ping';
    if (action === 'ping') return out_({ok: true, app: 'Zoe Hub', hub_version: HUB_VERSION, now: Date.now()});
    if (action === 'info') return out_(info_());
    if (action === 'push') return out_(push_(req));
    if (action === 'pull') return out_(pull_(req));
    if (action === 'claim') return out_(claim_(req));
    if (action.indexOf('phone_') === 0) return out_(phone_(req, false));
    if (action.indexOf('admin_') === 0) {
      if (!isAdmin_(req.admin)) return out_({ok: false, error: 'not the owner'});
      if (action === 'admin_list') return out_(adminList_());
      if (action === 'admin_person') return out_(adminPerson_(req));
      if (action === 'admin_remove') return out_(adminRemove_(req));
      if (action === 'admin_block') return out_(adminBlock_(req));
      if (action === 'admin_review') return out_(adminReview_(req));
      if (action === 'admin_approve') return out_(adminDecide_(req, true));
      if (action === 'admin_reject') return out_(adminDecide_(req, false));
    }
    return out_({ok: false, error: 'unknown action'});
  } catch (err) {
    return out_({ok: false, error: String(err && err.message || err)});
  }
}

function out_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function folder_(parent, name) {
  const found = parent.getFoldersByName(name);
  return found.hasNext() ? found.next() : parent.createFolder(name);
}

/** The "Zoe Hub" folder: found even if moved anywhere in My Drive (its id is remembered once found). */
function root_() {
  const props = PropertiesService.getScriptProperties();
  const savedId = props.getProperty('HUB_FOLDER_ID');
  if (savedId) {
    try {
      const saved = DriveApp.getFolderById(savedId);
      if (!saved.isTrashed()) return saved;
    } catch (err) { /* deleted: look again */ }
  }
  const candidates = [];
  const found = DriveApp.getFoldersByName(ROOT_NAME);
  while (found.hasNext()) {
    const folder = found.next();
    if (!folder.isTrashed()) candidates.push(folder);
  }
  // If there are several, the one holding everyone's learning (the hub folder)
  candidates.sort(function (a, b) { return (b.getFoldersByName('hub').hasNext() ? 1 : 0) - (a.getFoldersByName('hub').hasNext() ? 1 : 0); });
  const folder = candidates.length ? candidates[0] : DriveApp.getRootFolder().createFolder(ROOT_NAME);
  props.setProperty('HUB_FOLDER_ID', folder.getId());
  return folder;
}

function cleanId_(cid) { return /^[a-f0-9]{6,32}$/.test(String(cid || '')) ? String(cid) : null; }

// ---------------------------------------------------------------- owner rules
function rules_() {
  const found = root_().getFilesByName('_admin.json');
  let rules = {};
  if (found.hasNext()) {
    try { rules = JSON.parse(found.next().getBlob().getDataAsString('UTF-8')); } catch (err) { rules = {}; }
  }
  rules.blocked = rules.blocked || [];
  rules.removed = rules.removed || {};
  rules.epoch = rules.epoch || 1;
  rules.review = !!rules.review;
  return rules;
}

function saveRules_(rules, bump) {
  if (bump) rules.epoch = (rules.epoch || 1) + 1;   // everyone re-downloads, so removals reach them too
  const text = JSON.stringify(rules);
  const found = root_().getFilesByName('_admin.json');
  if (found.hasNext()) found.next().setContent(text);
  else root_().createFile('_admin.json', text, MimeType.PLAIN_TEXT);
}

function hash_(text) {
  return Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, String(text || ''), Utilities.Charset.UTF_8)
    .map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

function isAdmin_(key) {
  const saved = PropertiesService.getScriptProperties().getProperty('ADMIN_HASH');
  return !!(saved && key && hash_(key) === saved);
}

/** First time: the hub owner takes control from their own Zoe. Once taken, nobody else can. */
function claim_(req) {
  const props = PropertiesService.getScriptProperties();
  const saved = props.getProperty('ADMIN_HASH');
  if (saved) return isAdmin_(req.admin) ? {ok: true} : {ok: false, error: 'already claimed'};
  if (!req.admin || String(req.admin).length < 20) return {ok: false, error: 'bad key'};
  props.setProperty('ADMIN_HASH', hash_(req.admin));
  if (cleanId_(req.cid)) props.setProperty('ADMIN_CID', req.cid);
  return {ok: true};
}

// ---------------------------------------------------------------- people
function readRecord_(file) {
  try { return JSON.parse(file.getBlob().getDataAsString('UTF-8')); } catch (err) { return null; }
}

function recordFile_(cid) {
  const found = folder_(root_(), 'hub').getFilesByName(cid + '.json');
  return found.hasNext() ? found.next() : null;
}

/** Store a user's learning (each person writes only to their own file) */
function push_(req) {
  const cid = cleanId_(req.cid);
  if (!cid) return {ok: false, error: 'bad id'};
  const rules = rules_();
  if (rules.blocked.indexOf(cid) >= 0) return {ok: true, blocked: true};
  const files = {};
  let size = 0;
  ALLOWED_FILES.forEach(function (name) {
    const value = req.files && req.files[name];
    if (typeof value === 'string') { files[name] = value; size += value.length; }
  });
  if (size > MAX_PERSON_BYTES) return {ok: false, error: 'too large'};
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const file = recordFile_(cid);
    const record = (file && readRecord_(file)) || {cid: cid, files: {}};
    const owner = PropertiesService.getScriptProperties().getProperty('ADMIN_CID');
    record.cid = cid;
    record.version = String(req.version || '');
    if (rules.review && cid !== owner) {                 // Review mode: everyone gets it only after the owner checks it
      record.pending = files;
      record.pending_at = Date.now();
    } else {
      record.files = files;
      record.updated = Date.now();
      delete record.pending;
    }
    const text = JSON.stringify(record);
    if (file) file.setContent(text);
    else folder_(root_(), 'hub').createFile(cid + '.json', text, MimeType.PLAIN_TEXT);
    return {ok: true, now: Date.now(), pending: !!record.pending};
  } finally {
    lock.releaseLock();
  }
}

/** Someone's learning minus the items the owner removed */
function filtered_(cid, files, rules) {
  const removed = rules.removed[cid] || {};
  const out = {};
  Object.keys(files || {}).forEach(function (name) { out[name] = files[name]; });
  if (removed.examples && removed.examples.length && out['examples.csv']) {
    const rows = Utilities.parseCsv(out['examples.csv']);
    const kept = rows.filter(function (row, i) { return i === 0 || removed.examples.indexOf(row[0]) < 0; });
    out['examples.csv'] = kept.map(function (row) {
      return row.map(function (cell) { return /[",\n]/.test(cell) ? '"' + cell.replace(/"/g, '""') + '"' : cell; }).join(',');
    }).join('\r\n') + '\r\n';
  }
  ['skills', 'routines'].forEach(function (kind) {
    const name = kind + '.json';
    if (removed[kind] && removed[kind].length && out[name]) {
      try {
        const items = JSON.parse(out[name]);
        removed[kind].forEach(function (key) { delete items[key]; });
        out[name] = JSON.stringify(items);
      } catch (err) { /* keep as is */ }
    }
  });
  if (removed.memory && removed.memory.length && out['memory.jsonl']) {
    out['memory.jsonl'] = out['memory.jsonl'].split('\n').filter(function (line) {
      if (!line.trim()) return false;
      try { return removed.memory.indexOf(JSON.parse(line).q) < 0; } catch (err) { return false; }
    }).join('\n') + '\n';
  }
  return out;
}

/** Give others' new learning (what changed after `since`) */
function pull_(req) {
  const me = cleanId_(req.cid);
  const rules = rules_();
  let since = Number(req.since) || 0;
  if (req.epoch !== undefined && Number(req.epoch) !== rules.epoch) since = 0;   // When the owner changes something, everyone takes the full set again
  const startedAt = Date.now();
  const hub = folder_(root_(), 'hub');
  const changed = [];
  const all = hub.getFiles();
  let total = 0;
  while (all.hasNext()) {
    const file = all.next();
    total++;
    const time = file.getLastUpdated().getTime();
    if (time > since && file.getName() !== me + '.json') changed.push({file: file, time: time});
  }
  changed.sort(function (a, b) { return a.time - b.time; });
  const people = [];
  let bytes = 0, more = false, until = startedAt;
  for (let i = 0; i < changed.length; i++) {
    const record = readRecord_(changed[i].file);
    if (!record || !cleanId_(record.cid) || rules.blocked.indexOf(record.cid) >= 0) continue;
    const files = filtered_(record.cid, record.files || {}, rules);
    const size = JSON.stringify(files).length;
    if (people.length && bytes + size > MAX_REPLY_BYTES) { more = true; until = changed[i - 1].time; break; }
    bytes += size;
    people.push({cid: record.cid, updated: changed[i].time, files: files});
  }
  return {ok: true, now: until, more: more, people: people, total: total, epoch: rules.epoch, blocked: rules.blocked};
}

// ---------------------------------------------------------------- owner tools
function counts_(files) {
  files = files || {};
  const lines = function (text) { return (text || '').split('\n').filter(function (l) { return l.trim(); }).length; };
  const keys = function (text) { try { return Object.keys(JSON.parse(text || '{}')).length; } catch (err) { return 0; } };
  return {examples: Math.max(0, lines(files['examples.csv']) - 1), skills: keys(files['skills.json']),
          routines: keys(files['routines.json']), memory: lines(files['memory.jsonl'])};
}

function nameOf_(files) {
  try { return JSON.parse((files || {})['profile.json'] || '{}').name || ''; } catch (err) { return ''; }
}

function adminList_() {
  const rules = rules_();
  const owner = PropertiesService.getScriptProperties().getProperty('ADMIN_CID');
  const all = folder_(root_(), 'hub').getFiles();
  const people = [];
  while (all.hasNext()) {
    const record = readRecord_(all.next());
    if (!record || !cleanId_(record.cid)) continue;
    people.push({cid: record.cid, name: nameOf_(record.files) || nameOf_(record.pending), version: record.version || '',
                 updated: record.updated || 0, owner: record.cid === owner, blocked: rules.blocked.indexOf(record.cid) >= 0,
                 counts: counts_(filtered_(record.cid, record.files, rules)),
                 pending: record.pending ? counts_(record.pending) : null, pending_at: record.pending_at || 0});
  }
  people.sort(function (a, b) { return (b.updated || b.pending_at) - (a.updated || a.pending_at); });
  return {ok: true, review: rules.review, people: people};
}

function items_(files) {
  const out = {examples: [], skills: [], routines: [], memory: []};
  files = files || {};
  try {
    Utilities.parseCsv(files['examples.csv'] || '').forEach(function (row, i) {
      if (i > 0 && row[0]) out.examples.push({key: row[0], text: row[0], extra: row[1] || ''});
    });
  } catch (err) { /* ignore */ }
  ['skills', 'routines'].forEach(function (kind) {
    try {
      const items = JSON.parse(files[kind + '.json'] || '{}');
      Object.keys(items).forEach(function (key) {
        const item = items[key];
        out[kind].push(kind === 'skills' ? {key: key, text: item.name, extra: item.type + ': ' + item.value}
                                         : {key: key, text: key, extra: item});
      });
    } catch (err) { /* ignore */ }
  });
  (files['memory.jsonl'] || '').split('\n').forEach(function (line) {
    try { if (line.trim()) { const m = JSON.parse(line); out.memory.push({key: m.q, text: m.q, extra: String(m.a || '').slice(0, 200)}); } }
    catch (err) { /* ignore */ }
  });
  return out;
}

function adminPerson_(req) {
  const cid = cleanId_(req.cid);
  const file = cid && recordFile_(cid);
  if (!file) return {ok: false, error: 'not found'};
  const record = readRecord_(file) || {};
  const rules = rules_();
  return {ok: true, items: items_(filtered_(cid, record.files, rules)), pending: record.pending ? items_(record.pending) : null};
}

function adminRemove_(req) {
  const cid = cleanId_(req.cid);
  if (!cid || KINDS.indexOf(req.kind) < 0 || typeof req.key !== 'string') return {ok: false, error: 'bad request'};
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const rules = rules_();
    rules.removed[cid] = rules.removed[cid] || {};
    rules.removed[cid][req.kind] = rules.removed[cid][req.kind] || [];
    if (rules.removed[cid][req.kind].indexOf(req.key) < 0) rules.removed[cid][req.kind].push(req.key);
    saveRules_(rules, true);
  } finally {
    lock.releaseLock();
  }
  return {ok: true};
}

function adminBlock_(req) {
  const cid = cleanId_(req.cid);
  if (!cid) return {ok: false, error: 'bad id'};
  const rules = rules_();
  rules.blocked = rules.blocked.filter(function (c) { return c !== cid; });
  if (req.blocked) rules.blocked.push(cid);
  saveRules_(rules, true);
  return {ok: true};
}

function adminReview_(req) {
  const rules = rules_();
  rules.review = !!req.on;
  saveRules_(rules, false);
  return {ok: true};
}

function adminDecide_(req, approve) {
  const cid = cleanId_(req.cid);
  const file = cid && recordFile_(cid);
  if (!file) return {ok: false, error: 'not found'};
  const record = readRecord_(file) || {};
  if (record.pending) {
    if (approve) { record.files = record.pending; record.updated = Date.now(); }
    delete record.pending;
    delete record.pending_at;
    file.setContent(JSON.stringify(record));
  }
  return {ok: true};
}

// ---------------------------------------------------------------- installer
/** Which installer is newest, and its download link */
function info_() {
  const installer = folder_(root_(), 'installer');
  const files = installer.getFiles();
  let best = null, bestVersion = [0, 0, 0];
  while (files.hasNext()) {
    const file = files.next();
    const match = /^Zoe-Setup-(\d+)\.(\d+)\.(\d+)\.exe$/i.exec(file.getName());
    if (!match || file.isTrashed()) continue;
    const version = [Number(match[1]), Number(match[2]), Number(match[3])];
    if (!best || compare_(version, bestVersion) > 0) { best = file; bestVersion = version; }
  }
  const people = folder_(root_(), 'hub').getFiles();
  let count = 0;
  while (people.hasNext()) { people.next(); count++; }
  const hasAdmin = !!PropertiesService.getScriptProperties().getProperty('ADMIN_HASH');
  if (!best) return {ok: true, version: null, people: count, has_admin: hasAdmin, hub_version: HUB_VERSION};
  try {
    if (best.getSharingAccess() !== DriveApp.Access.ANYONE_WITH_LINK) {
      best.setSharing(DriveApp.Access.ANYONE_WITH_LINK, DriveApp.Permission.VIEW);
    }
  } catch (err) { /* some accounts do not allow link sharing */ }
  const id = best.getId();
  return {
    ok: true, people: count, has_admin: hasAdmin, hub_version: HUB_VERSION,
    version: bestVersion.join('.'), name: best.getName(), size: best.getSize(),
    download: 'https://drive.usercontent.google.com/download?id=' + id + '&export=download&confirm=t',
    page: 'https://drive.google.com/file/d/' + id + '/view'
  };
}

function compare_(a, b) {
  for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return 0;
}

/** Run once (▶ Run) so Google asks for permission and the "Zoe Hub" folder is created. */
function setup() {
  folder_(root_(), 'hub');
  folder_(root_(), 'installer');
  Logger.log('Zoe Hub is ready in My Drive / ' + ROOT_NAME);
}

/** If the owner's key is lost: running this once lets control be taken again from scratch. */
function resetOwner() {
  PropertiesService.getScriptProperties().deleteProperty('ADMIN_HASH');
  PropertiesService.getScriptProperties().deleteProperty('ADMIN_CID');
  Logger.log('Owner reset. Open Zoe → Settings → Shared learning → Take control.');
}


// ---------------------------------------------------------------------------
// 📱 Phone mailbox. box = a hash only the person's phone and PC can make; text = encrypted.
// in:<box>  phone → PC      out:<box>  PC → phone      seen:<box>  when the PC last checked
// ---------------------------------------------------------------------------
const BOX_MAX_ITEMS = 60;
const BOX_MAX_ITEM = 60000;
const BOX_TTL = 21600;   // 6 hours, the longest the cache keeps anything

function phone_(req, fromPhone) {
  const box = String(req.box || '');
  if (!/^[a-f0-9]{64}$/.test(box)) return {ok: false, error: 'bad box'};
  const action = req.action;
  const cache = CacheService.getScriptCache();
  if (fromPhone && action !== 'phone_send' && action !== 'phone_get') return {ok: false, error: 'not allowed'};
  if (!fromPhone && action !== 'phone_take' && action !== 'phone_reply') return {ok: false, error: 'not allowed'};
  if (action === 'phone_send') return {ok: put_(cache, 'in:' + box, req.msg), pc_seen: Number(cache.get('seen:' + box) || 0), now: Date.now()};
  if (action === 'phone_reply') return {ok: put_(cache, 'out:' + box, req.msg)};
  if (action === 'phone_take') {
    cache.put('seen:' + box, String(Date.now()), BOX_TTL);
    return {ok: true, items: take_(cache, 'in:' + box)};
  }
  if (action === 'phone_get') return {ok: true, items: take_(cache, 'out:' + box), pc_seen: Number(cache.get('seen:' + box) || 0), now: Date.now()};
  return {ok: false, error: 'unknown action'};
}

function put_(cache, name, msg) {
  msg = String(msg || '');
  if (!msg || msg.length > BOX_MAX_ITEM || !/^[A-Za-z0-9+\/=_-]+$/.test(msg)) return false;
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    let items = [];
    try { items = JSON.parse(cache.get(name) || '[]'); } catch (err) { items = []; }
    items.push(msg);
    while (items.length > BOX_MAX_ITEMS || JSON.stringify(items).length > 95000) items.shift();
    cache.put(name, JSON.stringify(items), BOX_TTL);
    return true;
  } finally {
    lock.releaseLock();
  }
}

function take_(cache, name) {
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    let items = [];
    try { items = JSON.parse(cache.get(name) || '[]'); } catch (err) { items = []; }
    if (items.length) cache.remove(name);
    return items;
  } finally {
    lock.releaseLock();
  }
}

const PHONE_HTML = String.raw`<!DOCTYPE html>
<html lang="bn">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<style>
  :root { --bg:#17142b; --panel:#221d3d; --zoe:#2a2450; --me:#a99cff; --me-ink:#17142b; --ink:#ece9ff; --dim:#9a93c4;
          --ok:#5fd39a; --off:#ff8f8f; --line:#3a3366; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--ink);
               font:16px/1.5 "Noto Sans Bengali","Hind Siliguri",system-ui,sans-serif; }
  body { display:flex; flex-direction:column; height:100dvh; }
  header { display:flex; align-items:center; gap:10px; padding:12px 16px; background:var(--panel); border-bottom:1px solid var(--line); }
  header h1 { margin:0; font-size:20px; letter-spacing:.5px; }
  #status { font-size:13px; color:var(--dim); display:flex; align-items:center; gap:6px; margin-left:auto; }
  #dot { width:9px; height:9px; border-radius:50%; background:var(--dim); }
  #dot.on { background:var(--ok); } #dot.off { background:var(--off); }
  header button { background:none; border:0; color:var(--ink); font-size:20px; padding:4px; }
  #log { flex:1; overflow-y:auto; padding:14px 12px 8px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:86%; padding:10px 14px; border-radius:18px; white-space:pre-wrap; word-wrap:break-word; }
  .me { align-self:flex-end; background:var(--me); color:var(--me-ink); border-bottom-right-radius:6px; }
  .zoe { align-self:flex-start; background:var(--zoe); border-bottom-left-radius:6px; }
  .zoe.wait { color:var(--dim); font-style:italic; }
  .note { align-self:center; font-size:13px; color:var(--dim); text-align:center; max-width:92%; }
  .acts { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
  .acts a, .acts button { display:inline-block; padding:8px 14px; border-radius:999px; border:1px solid var(--me);
            color:var(--ink); background:transparent; text-decoration:none; font:inherit; font-size:15px; }
  .acts .main { background:var(--me); color:var(--me-ink); border-color:var(--me); }
  .time { display:block; font-size:11px; opacity:.6; margin-top:4px; }
  form { display:flex; gap:8px; padding:10px 10px calc(10px + env(safe-area-inset-bottom)); background:var(--panel); border-top:1px solid var(--line); }
  textarea { flex:1; resize:none; border:1px solid var(--line); border-radius:22px; background:var(--bg); color:var(--ink);
             font:inherit; padding:10px 16px; max-height:120px; outline:none; }
  textarea:focus { border-color:var(--me); }
  form button { width:46px; height:46px; border-radius:50%; border:0; background:var(--me); color:var(--me-ink); font-size:20px; flex:none; }
  form button#mic { background:var(--zoe); color:var(--ink); }
  form button#mic.rec { background:var(--off); }
  #setup { display:none; padding:28px 22px; line-height:1.7; }
  #setup b { color:var(--me); }
  .chips { display:flex; gap:8px; overflow-x:auto; padding:0 12px 8px; }
  .chips button { flex:none; border:1px solid var(--line); background:var(--panel); color:var(--ink); border-radius:999px; padding:6px 12px; font:inherit; font-size:14px; }
</style>
</head>
<body>
<header>
  <h1>Zoe</h1>
  <div id="status"><span id="dot"></span><span id="statusText">সংযোগ হচ্ছে…</span></div>
  <button id="speak" title="উত্তর পড়ে শোনানো">🔈</button>
</header>
<div id="setup">
  <p>এই ফোনটা এখনো আপনার পিসির Zoe-র সাথে যুক্ত হয়নি।</p>
  <p>পিসিতে Zoe খুলে <b>সেটিংস → 📱 ফোন</b> থেকে লিংকটা এই ফোনে খুলুন। একবার খুললেই মনে থাকবে।</p>
</div>
<div id="log"></div>
<div class="chips" id="chips"></div>
<form id="form">
  <button type="button" id="mic" title="বলে দিন">🎤</button>
  <textarea id="text" rows="1" placeholder="Zoe-কে বলুন… (যেমন: das ke call dao)"></textarea>
  <button type="submit" title="পাঠান">➤</button>
</form>
<script>
(function () {
  "use strict";
  var api = window.ZOE_API || function (req) {
    return new Promise(function (ok, fail) {
      google.script.run.withSuccessHandler(ok).withFailureHandler(fail).phoneApi(req);
    });
  };
  var store = {
    get: function (k) { try { return localStorage.getItem("zoe_" + k); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem("zoe_" + k, v); } catch (e) {} }
  };
  var te = new TextEncoder(), td = new TextDecoder();
  var keys = null, box = "", pending = {}, history = [], pcSeen = 0, speakOn = store.get("speak") === "1";
  var log = document.getElementById("log");

  // ---------- crypto: HMAC-SHA256 stream + tag (the PC does exactly the same) ----------
  function b64u(bytes) {
    var s = ""; for (var i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  function unb64u(text) {
    text = text.replace(/-/g, "+").replace(/_/g, "/"); while (text.length % 4) text += "=";
    var s = atob(text), out = new Uint8Array(s.length);
    for (var i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  function join(a, b) { var out = new Uint8Array(a.length + b.length); out.set(a, 0); out.set(b, a.length); return out; }
  function hmacKey(raw) { return crypto.subtle.importKey("raw", raw, {name: "HMAC", hash: "SHA-256"}, false, ["sign"]); }
  function sign(key, data) { return crypto.subtle.sign("HMAC", key, data).then(function (b) { return new Uint8Array(b); }); }
  function hex(bytes) { return Array.prototype.map.call(bytes, function (x) { return ("0" + x.toString(16)).slice(-2); }).join(""); }

  function setupKeys(secret) {
    return hmacKey(secret).then(function (master) {
      return Promise.all([sign(master, te.encode("zoe-enc")), sign(master, te.encode("zoe-mac")), sign(master, te.encode("zoe-box"))]);
    }).then(function (parts) {
      return Promise.all([hmacKey(parts[0]), hmacKey(parts[1]), crypto.subtle.digest("SHA-256", parts[2])]);
    }).then(function (done) {
      keys = {enc: done[0], mac: done[1]};
      box = hex(new Uint8Array(done[2]));
    });
  }
  function stream(nonce, length) {
    var blocks = [], count = Math.ceil(length / 32);
    for (var i = 0; i < count; i++) {
      var ctr = new Uint8Array([i >>> 24 & 255, i >>> 16 & 255, i >>> 8 & 255, i & 255]);
      blocks.push(sign(keys.enc, join(nonce, ctr)));
    }
    return Promise.all(blocks).then(function (parts) {
      var out = new Uint8Array(count * 32);
      parts.forEach(function (p, i) { out.set(p, i * 32); });
      return out.subarray(0, length);
    });
  }
  function seal(obj) {
    var plain = te.encode(JSON.stringify(obj)), nonce = crypto.getRandomValues(new Uint8Array(16)), ct;
    return stream(nonce, plain.length).then(function (ks) {
      ct = plain.map(function (x, i) { return x ^ ks[i]; });
      return sign(keys.mac, join(nonce, ct));
    }).then(function (tag) { return b64u(join(join(nonce, ct), tag.subarray(0, 16))); });
  }
  function open(text) {
    var raw = unb64u(text);
    if (raw.length < 33) return Promise.reject("short");
    var nonce = raw.subarray(0, 16), ct = raw.subarray(16, raw.length - 16), tag = raw.subarray(raw.length - 16);
    return sign(keys.mac, join(nonce, ct)).then(function (want) {
      var diff = 0; for (var i = 0; i < 16; i++) diff |= want[i] ^ tag[i];
      if (diff) throw "bad tag";
      return stream(nonce, ct.length);
    }).then(function (ks) { return JSON.parse(td.decode(ct.map(function (x, i) { return x ^ ks[i]; }))); });
  }

  // ---------- chat ----------
  function clock(t) { var d = new Date(t || Date.now()); return ("0" + d.getHours()).slice(-2) + ":" + ("0" + d.getMinutes()).slice(-2); }
  function bubble(who, text, extra) {
    var div = document.createElement("div");
    div.className = "msg " + who;
    div.textContent = text;
    if (extra && extra.actions && extra.actions.length) {
      var row = document.createElement("div"); row.className = "acts";
      extra.actions.forEach(function (a, i) {
        var el;
        if (a.url) {
          el = document.createElement("a"); el.href = a.url; el.target = /^(tel|sms):/.test(a.url) ? "_top" : "_blank"; el.rel = "noopener";
        } else {
          el = document.createElement("button"); el.type = "button";
          el.onclick = function () { row.remove(); a.run(); };
        }
        el.textContent = a.label; if (i === 0) el.className = "main";
        row.appendChild(el);
      });
      div.appendChild(row);
    }
    var t = document.createElement("span"); t.className = "time"; t.textContent = clock(extra && extra.time);
    div.appendChild(t);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return div;
  }
  function note(text) { var div = document.createElement("div"); div.className = "note"; div.textContent = text; log.appendChild(div); log.scrollTop = log.scrollHeight; }
  function remember(entry) { history.push(entry); history = history.slice(-120); store.set("history", JSON.stringify(history)); }
  function say(text) {
    if (!speakOn || !window.speechSynthesis) return;
    var u = new SpeechSynthesisUtterance(text.replace(/[\u{1F300}-\u{1FAFF}\u2600-\u27BF]/gu, ""));
    u.lang = /[\u0980-\u09FF]/.test(text) ? "bn-BD" : "en-US";
    speechSynthesis.cancel(); speechSynthesis.speak(u);
  }

  function send(text, confirmed) {
    text = (text || "").trim();
    if (!text || !keys) return;
    var id = Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
    if (!confirmed) { bubble("me", text); remember({who: "me", text: text, time: Date.now()}); }
    var wait = bubble("zoe wait", (pcAlive() || !pcSeen) ? "Zoe করছে…" : "পিসি সাড়া দিচ্ছে না, চালু হলে করে দেবে…");
    pending[id] = {wait: wait, text: text, at: Date.now()};
    seal({type: "cmd", id: id, t: Date.now(), text: text, confirmed: !!confirmed}).then(function (msg) {
      return api({action: "phone_send", box: box, msg: msg});
    }).then(function (res) {
      if (!res || !res.ok) throw (res && res.error) || "send failed";
      if (res.pc_seen) pcSeen = res.pc_seen - (res.now - Date.now());
      showStatus(); fast = Date.now();
    }).catch(function () {
      wait.textContent = "পাঠানো গেল না, ইন্টারনেট দেখে আবার চেষ্টা করুন।"; delete pending[id];
    });
  }

  function handle(m) {
    if (m.type === "reply") {
      var p = pending[m.re];
      if (p) { p.wait.remove(); delete pending[m.re]; }
      var r = m.result || {}, steps = r.steps || [], actions = [];
      var text = steps.map(function (s) { return s.reply; }).filter(Boolean).join("\n");
      (m.open || []).forEach(function (o) { actions.push({label: o.label, url: o.url}); });
      if (r.confirm) {
        text = (text ? text + "\n" : "") + (r.confirm.question || r.confirm.text || "নিশ্চিত?");
        var original = p ? p.text : m.text;
        actions.push({label: "হ্যাঁ, করো", run: function () { send(original, true); }});
        actions.push({label: "না", run: function () { note("বাদ দিলাম।"); }});
      }
      text = text || "হয়ে গেছে।";
      bubble("zoe", text, {actions: actions, time: m.t});
      remember({who: "zoe", text: text, time: m.t, open: m.open || []});
      say(text);
    } else if (m.type === "notify") {
      var line = "🔔 " + (m.title || "") + (m.text ? "\n" + m.text : "");
      var acts = (m.open || []).map(function (o) { return {label: o.label, url: o.url}; });
      bubble("zoe", line, {time: m.t, actions: acts}); remember({who: "zoe", text: line, time: m.t, open: m.open || []}); say(m.text || m.title || "");
      if (window.Notification && Notification.permission === "granted") { try { new Notification(m.title || "Zoe", {body: m.text || ""}); } catch (e) {} }
    } else if (m.type === "hello") {
      renderChips(m.suggest || []);
    }
  }

  // ---------- polling ----------
  var fast = 0, busy = false;
  function pcAlive() { return pcSeen && Date.now() - pcSeen < 45000; }
  function showStatus() {
    var dot = document.getElementById("dot"), st = document.getElementById("statusText");
    dot.className = pcAlive() ? "on" : "off";
    st.textContent = pcAlive() ? "পিসি অনলাইন" : (pcSeen ? "পিসি বন্ধ বা Zoe চলছে না" : "পিসির খোঁজ নেই");
  }
  function poll() {
    if (busy || !keys) return;
    busy = true;
    api({action: "phone_get", box: box}).then(function (res) {
      if (!res || !res.ok) return;
      if (res.pc_seen) pcSeen = res.pc_seen - (res.now - Date.now());
      showStatus();
      return (res.items || []).reduce(function (chain, item) {
        return chain.then(function () { return open(item).then(handle, function () {}); });
      }, Promise.resolve());
    }).catch(function () {}).then(function () {
      busy = false;
      Object.keys(pending).forEach(function (id) {
        if (Date.now() - pending[id].at > 120000) { pending[id].wait.textContent = "অনেকক্ষণ উত্তর আসেনি। পিসিতে Zoe চালু আছে তো?"; delete pending[id]; }
      });
    });
  }
  function loop() {
    var hurry = Date.now() - fast < 120000 || Object.keys(pending).length;
    poll();
    setTimeout(loop, document.hidden ? 15000 : hurry ? 2000 : 5000);
  }

  function renderChips(list) {
    var chips = document.getElementById("chips"); chips.innerHTML = "";
    list.slice(0, 6).forEach(function (t) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = t;
      b.onclick = function () { send(t); }; chips.appendChild(b);
    });
  }

  // ---------- input ----------
  var box_ = document.getElementById("text");
  document.getElementById("form").onsubmit = function (e) { e.preventDefault(); var t = box_.value; box_.value = ""; grow(); send(t); };
  box_.addEventListener("keydown", function (e) { if (e.key === "Enter" && !e.shiftKey && window.innerWidth > 700) { e.preventDefault(); document.getElementById("form").requestSubmit(); } });
  function grow() { box_.style.height = "auto"; box_.style.height = Math.min(box_.scrollHeight, 120) + "px"; }
  box_.addEventListener("input", grow);
  var speakBtn = document.getElementById("speak");
  function paintSpeak() { speakBtn.textContent = speakOn ? "🔊" : "🔈"; }
  speakBtn.onclick = function () { speakOn = !speakOn; store.set("speak", speakOn ? "1" : "0"); paintSpeak(); if (window.Notification && Notification.permission === "default") Notification.requestPermission(); };
  paintSpeak();
  var mic = document.getElementById("mic"), Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
  mic.onclick = function () {
    if (!Rec) { note("এখানে সরাসরি মাইক চলে না। কিবোর্ডের 🎤 চেপে বলুন, লেখা হয়ে যাবে।"); box_.focus(); return; }
    var rec = new Rec(); rec.lang = store.get("lang") || "bn-BD"; rec.interimResults = false;
    mic.className = "rec";
    rec.onresult = function (e) { box_.value = e.results[0][0].transcript; grow(); };
    rec.onerror = function () { note("মাইক চালু হলো না। কিবোর্ডের 🎤 চেপে বলুন।"); };
    rec.onend = function () { mic.className = ""; if (box_.value.trim()) document.getElementById("form").requestSubmit(); };
    try { rec.start(); } catch (e) { mic.className = ""; note("মাইক চালু হলো না। কিবোর্ডের 🎤 চেপে বলুন।"); }
  };

  // ---------- start ----------
  function start(secret) {
    try { history = JSON.parse(store.get("history") || "[]"); } catch (e) { history = []; }
    history.forEach(function (h) { bubble(h.who, h.text, {time: h.time, actions: (h.open || []).map(function (o) { return {label: o.label, url: o.url}; })}); });
    setupKeys(secret).then(function () {
      if (!history.length) note("নমস্কার! যা বলবেন, পিসির Zoe করে দেবে। ফোনে কল বা মেসেজও করাতে পারেন: \"das ke call dao\"");
      seal({type: "hello", id: "h" + Date.now(), t: Date.now()}).then(function (msg) { return api({action: "phone_send", box: box, msg: msg}); }).catch(function () {});
      fast = Date.now(); loop();
    });
  }
  function begin(hash) {
    var m = /k=([A-Za-z0-9_-]{40,})/.exec(hash || "");
    if (m) store.set("key", m[1]);
    var key = store.get("key");
    if (!key) { document.getElementById("setup").style.display = "block"; document.getElementById("form").style.display = "none"; return; }
    start(unb64u(key));
  }
  if (window.ZOE_HASH !== undefined) begin(window.ZOE_HASH);
  else if (window.google && google.script && google.script.url) google.script.url.getLocation(function (loc) { begin(loc.hash); });
  else begin(location.hash);
})();
</script>
</body>
</html>
`;
