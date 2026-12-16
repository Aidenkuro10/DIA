"""Interface web simple pour DIA (FastAPI + page HTML autonome).

Fonctionnalités :
- Onglet « Voix » : enregistrement depuis le micro du navigateur (ou dépôt d'un
  fichier audio) -> appel de handler.handler en mode "voice" (language="wol")
  -> affichage de la transcription et de la réponse texte -> lecture du WAV.
- Onglet « TTS rapide » : texte wolof -> audio WAV joué dans le navigateur.
- Indicateur de santé / ping des modèles (mode "ping" du handler).

Lancement :
    python ui_voice.py
    # ou : uvicorn ui_voice:app --host 0.0.0.0 --port 7860

Variables d'environnement : UI_HOST (0.0.0.0), UI_PORT (7860).
handler.py et les modèles ne sont pas modifiés.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent
for _p in (str(_PROJECT_ROOT), str(_PROJECT_ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import handler as dia_handler  # noqa: E402

app = FastAPI(title="DIA — Interface vocale wolof", docs_url="/docs")

_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 Mo
_HANDLER_LOCK = threading.Lock()


def _call_handler(payload: dict[str, Any]) -> dict[str, Any]:
    """Appelle handler.handler de façon sérialisée (1 modèle lourd à la fois)."""
    with _HANDLER_LOCK:
        return dia_handler.handler({"input": payload})


def _is_wav(data: bytes) -> bool:
    return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _convert_to_wav_ffmpeg(raw: bytes, suffix: str = ".bin") -> bytes | None:
    """Repli serveur : convertit un audio non-WAV en WAV 16 kHz mono via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory(prefix="dia-ui-ffmpeg-") as tmpdir:
        src = Path(tmpdir) / f"input{suffix}"
        dst = Path(tmpdir) / "output.wav"
        src.write_bytes(raw)
        try:
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst),
                ],
                capture_output=True,
                timeout=60,
            )
            if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
                return dst.read_bytes()
        except Exception:  # noqa: BLE001
            return None
    return None


def _ensure_wav(raw: bytes, filename: str = "") -> bytes:
    if _is_wav(raw):
        return raw
    suffix = Path(filename).suffix or ".bin"
    converted = _convert_to_wav_ffmpeg(raw, suffix)
    if converted and _is_wav(converted):
        return converted
    raise HTTPException(
        status_code=400,
        detail=(
            "Format audio non WAV non converti (ffmpeg indisponible ou format non géré). "
            "Le navigateur convertit normalement l'enregistrement en WAV ; réessayez ou "
            "envoyez un fichier WAV."
        ),
    )


class TtsRequest(BaseModel):
    text: str
    language: str = "wol"
    speed: float = 1.0


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML_PAGE


@app.get("/api/ping")
async def api_ping() -> dict[str, Any]:
    return await asyncio.to_thread(_call_handler, {"mode": "ping"})


@app.post("/api/tts")
async def api_tts(req: TtsRequest) -> dict[str, Any]:
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Texte vide.")
    if len(text) > 2000:
        raise HTTPException(status_code=400, detail="Texte trop long (max 2000 caractères).")
    payload = {
        "mode": "tts",
        "text": text,
        "language": (req.language or "wol").strip().lower(),
        "speed": float(req.speed),
    }
    return await asyncio.to_thread(_call_handler, payload)


@app.post("/api/asr")
async def api_asr(audio: UploadFile = File(...), language: str = Form("wol")) -> dict[str, Any]:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Fichier audio vide.")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier audio trop volumineux (max 25 Mo).")
    wav_bytes = _ensure_wav(raw, audio.filename or "")
    payload = {
        "mode": "asr",
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "language": (language or "wol").strip().lower(),
    }
    return await asyncio.to_thread(_call_handler, payload)


@app.post("/api/voice")
async def api_voice(audio: UploadFile = File(...), language: str = Form("wol")) -> dict[str, Any]:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Fichier audio vide.")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier audio trop volumineux (max 25 Mo).")
    wav_bytes = _ensure_wav(raw, audio.filename or "")
    payload = {
        "mode": "voice",
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "language": (language or "wol").strip().lower(),
    }
    result = await asyncio.to_thread(_call_handler, payload)
    return result


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DIA — Voix wolof</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --accent:#22c55e; --accent2:#38bdf8; --text:#e2e8f0; --muted:#94a3b8; --err:#f87171; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); }
  header { padding:20px 24px 8px; }
  h1 { margin:0; font-size:1.5rem; }
  .sub { color:var(--muted); font-size:.9rem; margin-top:4px; }
  .tabs { display:flex; gap:8px; padding:16px 24px 0; }
  .tab { padding:10px 18px; border-radius:10px 10px 0 0; background:#16213a; color:var(--muted); border:1px solid #334155; border-bottom:none; cursor:pointer; font-weight:600; }
  .tab.active { background:var(--card); color:var(--text); }
  .panel { display:none; padding:20px 24px 40px; }
  .panel.active { display:block; }
  .card { background:var(--card); border:1px solid #334155; border-radius:14px; padding:18px; max-width:860px; margin-bottom:16px; }
  label { display:block; font-size:.85rem; color:var(--muted); margin-bottom:6px; }
  textarea, input[type=text], select { width:100%; background:#0b1220; color:var(--text); border:1px solid #334155; border-radius:10px; padding:10px 12px; font-size:1rem; font-family:inherit; }
  textarea { min-height:90px; resize:vertical; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:12px; }
  button { border:none; border-radius:10px; padding:11px 18px; font-size:.95rem; font-weight:600; cursor:pointer; color:#04120a; background:var(--accent); }
  button.secondary { background:#334155; color:var(--text); }
  button.rec { background:#ef4444; color:#fff; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .status { font-size:.85rem; color:var(--muted); margin-top:10px; min-height:1.2rem; }
  .error { color:var(--err); white-space:pre-wrap; }
  .result { margin-top:14px; }
  .result p.label { margin:10px 0 4px; font-size:.8rem; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }
  .result .value { background:#0b1220; border:1px solid #334155; border-radius:10px; padding:10px 12px; white-space:pre-wrap; word-break:break-word; }
  audio { width:100%; margin-top:10px; }
  .pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:.75rem; background:#0b1220; border:1px solid #334155; color:var(--muted); margin-right:6px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#64748b; margin-right:6px; }
  .dot.ok { background:var(--accent); } .dot.ko { background:var(--err); }
  .hidden { display:none; }
</style>
</head>
<body>
<header>
  <h1>DIA — assistant vocal wolof</h1>
  <div class="sub">Enregistrez votre voix ou déposez un audio, ou générez rapidement une voix wolof.</div>
</header>

<div class="tabs">
  <div class="tab active" data-tab="voice">Voix → Réponse</div>
  <div class="tab" data-tab="tts">TTS rapide</div>
</div>

<section class="panel active" id="panel-voice">
  <div class="card">
    <div style="margin-bottom:10px"><span id="ping-dot" class="dot"></span><span id="ping-text" class="sub">Vérification du serveur…</span></div>
    <label>Langue d'entrée</label>
    <select id="voice-lang">
      <option value="wol" selected>Wolof (wol → sokho2/mms-300m-wolof)</option>
      <option value="fra">Français (fra → mms-1b-all)</option>
      <option value="ful">Pulaar (ful → OmniASR, repli mms-1b-all)</option>
      <option value="ff">Pulaar (ff → même route que ful)</option>
      <option value="dyo">Diola (dyo → mms-1b-all)</option>
      <option value="eng">English (eng → mms-1b-all)</option>
    </select>

    <div class="row">
      <button id="btn-rec" class="rec">🎤 Enregistrer</button>
      <button id="btn-stop" class="secondary" disabled>⏹ Arrêter</button>
      <span id="rec-timer" class="sub"></span>
    </div>
    <div class="row">
      <input type="file" id="voice-file" accept="audio/*" />
      <button id="btn-send-voice" class="secondary">Envoyer l'audio</button>
    </div>
    <div id="voice-status" class="status"></div>
    <div id="voice-result" class="result hidden">
      <p class="label">Modèle ASR utilisé</p>
      <div class="value" id="voice-asr-engine"></div>
      <p class="label">Transcription brute (CTC)</p>
      <div class="value" id="voice-asr-raw"></div>
      <p class="label">Transcription normalisée</p>
      <div class="value" id="voice-transcript"></div>
      <p class="label">Interprétation retenue</p>
      <div class="value" id="voice-interpretation"></div>
      <p class="label">Réponse de Dia</p>
      <div class="value" id="voice-response"></div>
      <p class="label">Audio de réponse</p>
      <audio id="voice-audio" controls></audio>
      <div class="row" id="voice-meta"></div>
    </div>
  </div>
</section>

<section class="panel" id="panel-tts">
  <div class="card">
    <label>Texte wolof à synthétiser</label>
    <textarea id="tts-text" placeholder="Ex. : Salaam aleekum, nanga def?">Salaam aleekum, nanga def?</textarea>
    <div class="row">
      <div style="flex:1; min-width:160px">
        <label>Langue</label>
        <select id="tts-lang">
          <option value="wol" selected>Wolof (wol)</option>
          <option value="fra">Français (fra)</option>
          <option value="eng">English (eng)</option>
        </select>
      </div>
      <div style="flex:1; min-width:160px">
        <label>Vitesse</label>
        <select id="tts-speed">
          <option value="0.92">0.92 — lent</option>
          <option value="1.00" selected>1.00 — naturel</option>
          <option value="1.12">1.12 — rapide</option>
        </select>
      </div>
    </div>
    <div class="row">
      <button id="btn-tts">🔊 Générer l'audio</button>
    </div>
    <div id="tts-status" class="status"></div>
    <div id="tts-result" class="result hidden">
      <p class="label">Audio généré</p>
      <audio id="tts-audio" controls></audio>
      <div class="row" id="tts-meta"></div>
    </div>
  </div>
</section>

<script>
const $ = (id) => document.getElementById(id);
let mediaRecorder = null, recordedChunks = [], recordStream = null, timerHandle = null, recordStart = 0;

document.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  tab.classList.add('active');
  $('panel-' + tab.dataset.tab).classList.add('active');
}));

async function checkPing() {
  try {
    const r = await fetch('/api/ping');
    const j = await r.json();
    const ok = j.status === 'success';
    $('ping-dot').className = 'dot ' + (ok ? 'ok' : 'ko');
    const mp = j.models_present || {};
    $('ping-text').textContent = ok ? 'Serveur prêt (modèles : ' + Object.entries(mp).map(([k,v]) => k + '=' + (v?'ok':'manquant')).join(', ') + ')' : 'Serveur en erreur';
  } catch (e) {
    $('ping-dot').className = 'dot ko';
    $('ping-text').textContent = 'Serveur injoignable';
  }
}
checkPing();

function setStatus(elId, msg, isError=false) {
  const el = $(elId);
  el.textContent = msg || '';
  el.className = 'status' + (isError ? ' error' : '');
}

function resetAudio(audioId) {
  const a = $(audioId);
  if (a.dataset.url) { URL.revokeObjectURL(a.dataset.url); delete a.dataset.url; }
  a.removeAttribute('src');
}

function playBase64Audio(audioId, b64) {
  const a = $(audioId);
  resetAudio(audioId);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], { type: 'audio/wav' });
  const url = URL.createObjectURL(blob);
  a.src = url;
  a.dataset.url = url;
  a.play().catch(() => {});
}

// Convertit un enregistrement (webm/ogg/mp4…) en WAV PCM16 mono 16 kHz lisible par le backend.
async function blobToWav16k(blob) {
  const arrayBuf = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
  } finally {
    try { await ctx.close(); } catch (e) {}
  }
  const targetRate = 16000;
  const duration = Math.max(0.05, decoded.duration);
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const offline = new OfflineCtx(1, Math.ceil(duration * targetRate), targetRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  const channel = rendered.getChannelData(0);
  const buf = new ArrayBuffer(44 + channel.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + channel.length * 2, true); writeStr(8, 'WAVE');
  writeStr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, channel.length * 2, true);
  let off = 44;
  for (let i = 0; i < channel.length; i++, off += 2) {
    let s = Math.max(-1, Math.min(1, channel[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([view], { type: 'audio/wav' });
}

function fmtAudioMeta(d) {
  const st = d.audio_stats || {};
  const bits = [];
  if (st.duration_s !== undefined) bits.push(st.duration_s + ' s');
  if (st.samplerate) bits.push(st.samplerate + ' Hz');
  if (d.response_language) bits.push('langue=' + d.response_language);
  if (d.llm_called) bits.push('IA=DeepSeek' + (d.llm_error ? ' (erreur)' : ''));
  else if (d.response_text) bits.push('IA=règles locales');
  if (d.asr_confidence !== null && d.asr_confidence !== undefined) bits.push('confiance ASR=' + d.asr_confidence);
  if (d.asr_clarity !== null && d.asr_clarity !== undefined) bits.push('clarté=' + d.asr_clarity);
  if (d.asr_noisy) bits.push('ASR bruitée');
  if (d.llm_uncertain) bits.push('interprétation incertaine');
  if (d.asr_engine) bits.push('ASR=' + d.asr_engine);
  if (d.asr_fallback_reason) bits.push('repli ASR');
  if (d.tts_engine) bits.push('TTS=' + d.tts_engine);
  if (d.timings && d.timings.total_s !== undefined) bits.push('total=' + d.timings.total_s + ' s');
  return bits.map(b => '<span class="pill">' + b + '</span>').join('');
}

async function sendVoiceBlob(blob) {
  setStatus('voice-status', 'Conversion de l\'audio en WAV 16 kHz…');
  let wavBlob;
  try {
    wavBlob = await blobToWav16k(blob);
  } catch (e) {
    setStatus('voice-status', 'Impossible de décoder l\'enregistrement dans le navigateur : ' + e, true);
    return;
  }
  const fd = new FormData();
  fd.append('audio', wavBlob, 'voice.wav');
  fd.append('language', $('voice-lang').value);
  $('btn-send-voice').disabled = true;
  const started = performance.now();
  setStatus('voice-status', 'Envoi au serveur… (ASR + réponse + TTS peuvent prendre du temps)');
  try {
    const r = await fetch('/api/voice', { method: 'POST', body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || ('HTTP ' + r.status));
    if (j.status !== 'success') throw new Error(j.error || 'Erreur du handler');
    $('voice-result').classList.remove('hidden');
    $('voice-asr-engine').textContent = j.asr_engine || j.engine || '—';
    $('voice-asr-raw').textContent = j.asr_raw_text || j.transcript || '—';
    $('voice-transcript').textContent = j.transcript || '—';
    $('voice-interpretation').textContent = j.llm_interpretation || '—';
    $('voice-response').textContent = j.response_text || '—';
    $('voice-meta').innerHTML = fmtAudioMeta(j) + '<span class="pill">aller-retour ' + ((performance.now() - started) / 1000).toFixed(1) + ' s</span>';
    playBase64Audio('voice-audio', j.audio_base64);
    setStatus('voice-status', 'Terminé.');
  } catch (e) {
    setStatus('voice-status', String(e.message || e), true);
  } finally {
    $('btn-send-voice').disabled = false;
  }
}

$('btn-rec').addEventListener('click', async () => {
  setStatus('voice-status', 'Demande d\'accès au micro…');
  try {
    recordStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    setStatus('voice-status', 'Accès micro refusé : ' + e, true);
    return;
  }
  recordedChunks = [];
  const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'].find(m => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || '';
  mediaRecorder = mime ? new MediaRecorder(recordStream, { mimeType: mime }) : new MediaRecorder(recordStream);
  mediaRecorder.ondataavailable = e => { if (e.data && e.data.size) recordedChunks.push(e.data); };
  mediaRecorder.onstop = async () => {
    recordStream.getTracks().forEach(t => t.stop());
    clearInterval(timerHandle);
    $('rec-timer').textContent = '';
    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
    if (!blob.size) { setStatus('voice-status', 'Enregistrement vide.', true); return; }
    await sendVoiceBlob(blob);
  };
  mediaRecorder.start();
  recordStart = Date.now();
  $('btn-rec').disabled = true; $('btn-stop').disabled = false;
  setStatus('voice-status', 'Enregistrement en cours…');
  timerHandle = setInterval(() => {
    $('rec-timer').textContent = ((Date.now() - recordStart) / 1000).toFixed(1) + ' s';
  }, 100);
});

$('btn-stop').addEventListener('click', () => {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
  $('btn-stop').disabled = true; $('btn-rec').disabled = false;
});

$('btn-send-voice').addEventListener('click', async () => {
  const f = $('voice-file').files[0];
  if (!f) { setStatus('voice-status', 'Choisissez un fichier audio ou enregistrez avec le micro.', true); return; }
  await sendVoiceBlob(f);
});

$('btn-tts').addEventListener('click', async () => {
  const text = $('tts-text').value.trim();
  if (!text) { setStatus('tts-status', 'Saisissez un texte wolof.', true); return; }
  $('btn-tts').disabled = true;
  setStatus('tts-status', 'Génération en cours…');
  const started = performance.now();
  try {
    const r = await fetch('/api/tts', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, language: $('tts-lang').value, speed: parseFloat($('tts-speed').value) })
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || ('HTTP ' + r.status));
    if (j.status !== 'success') throw new Error(j.error || 'Erreur du handler');
    $('tts-result').classList.remove('hidden');
    playBase64Audio('tts-audio', j.audio_base64);
    const st = j.audio_stats || {};
    const t = j.timings || {};
    $('tts-meta').innerHTML =
      (st.duration_s !== undefined ? '<span class="pill">' + st.duration_s + ' s</span>' : '') +
      (st.samplerate ? '<span class="pill">' + st.samplerate + ' Hz</span>' : '') +
      (t.tts_synthesis_s !== undefined ? '<span class="pill">synthèse ' + t.tts_synthesis_s + ' s</span>' : '') +
      '<span class="pill">aller-retour ' + ((performance.now() - started) / 1000).toFixed(1) + ' s</span>';
    setStatus('tts-status', 'Audio généré.');
  } catch (e) {
    setStatus('tts-status', String(e.message || e), true);
  } finally {
    $('btn-tts').disabled = false;
  }
});
</script>
</body>
</html>
"""


def main() -> None:
    import uvicorn

    host = os.environ.get("UI_HOST", "0.0.0.0")
    port = int(os.environ.get("UI_PORT", "7860"))
    print(f"[ui_voice] DIA UI sur http://{host}:{port}", flush=True)
    ping = _call_handler({"mode": "ping"})
    print("[ui_voice] ping:", json.dumps(ping, ensure_ascii=False), flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
