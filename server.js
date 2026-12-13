require('dotenv').config();
const express = require('express');
const helmet = require('helmet');
const crypto = require('crypto');
const dns = require('dns');
const fs = require('fs');
const path = require('path');
const https = require('https');
const http = require('http');
const zlib = require('zlib');
const { GoogleGenAI, ThinkingLevel } = require('@google/genai');

function cleanEnv(val) {
  return String(val || '').trim().replace(/^["'`]+|["'`]+$/g, '').trim();
}

function cleanKey(val) {
  return cleanEnv(val).replace(/^Bearer\s+/i, '').trim();
}

function isPlaceholderKey(val) {
  if (!val || val.length < 12) return true;
  return /^(your[_-]?|my[_-]?|replace[_-]?|placeholder|changeme|example|test[_-]?key|xxx+)/i.test(val);
}

const app = express();
const PORT = Number(process.env.PORT || 3000);
const ROOT = __dirname;
const DATA_DIR = process.env.DATA_DIR || path.join(ROOT, 'data');
const TELEMETRY_FILE = path.join(DATA_DIR, 'telemetry.json');

const RAW_NVIDIA_KEY = cleanKey(process.env.NVIDIA_API_KEY);
const RAW_API_KEY = cleanKey(process.env.API_KEY);
const RAW_GEMINI_KEY = cleanKey(process.env.GEMINI_API_KEY);
const EXPLICIT_BASE_URL = cleanEnv(process.env.NVIDIA_URL || process.env.API_BASE_URL).replace(/\/$/, '');
const VALID_RAW_API_KEY = !isPlaceholderKey(RAW_NVIDIA_KEY)
  ? RAW_NVIDIA_KEY
  : (!isPlaceholderKey(RAW_API_KEY) ? RAW_API_KEY : '');
const VALID_RAW_GEMINI_KEY = isPlaceholderKey(RAW_GEMINI_KEY) ? '' : RAW_GEMINI_KEY;

const API_KEY_IS_GEMINI = /^AIza/i.test(VALID_RAW_API_KEY);
const API_KEY_IS_GROQ = /^gsk_/i.test(VALID_RAW_API_KEY);
const API_KEY_IS_OPENROUTER = /^sk-or-/i.test(VALID_RAW_API_KEY);
const API_KEY_IS_OPENAI = /^sk-(?!or-)/i.test(VALID_RAW_API_KEY);
const API_KEY_IS_NVIDIA = /^nvapi-/i.test(VALID_RAW_API_KEY);
const API_KEY_IS_JWT = /^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/.test(VALID_RAW_API_KEY);

const INFERRED_BASE_URL = EXPLICIT_BASE_URL || (
  API_KEY_IS_GROQ ? 'https://api.groq.com/openai/v1'
    : API_KEY_IS_OPENROUTER ? 'https://openrouter.ai/api/v1'
    : API_KEY_IS_OPENAI ? 'https://api.openai.com/v1'
    : 'https://integrate.api.nvidia.com/v1'
);
const API_BASE_URL = INFERRED_BASE_URL.replace(/\/chat\/completions$/i, '').replace(/\/$/, '');
const API_CHAT_URL = /\/chat\/completions$/i.test(INFERRED_BASE_URL)
  ? INFERRED_BASE_URL
  : `${API_BASE_URL}/chat/completions`;
const IS_NVIDIA_API = /nvidia\.com/i.test(API_BASE_URL);

// Avoid sending mismatched or malformed non-NVIDIA keys to integrate.api.nvidia.com (which always returns 401)
const API_KEY = (API_KEY_IS_GEMINI && IS_NVIDIA_API)
  ? ''
  : (IS_NVIDIA_API && VALID_RAW_API_KEY && !API_KEY_IS_NVIDIA && !API_KEY_IS_JWT)
    ? ''
    : VALID_RAW_API_KEY;

const GEMINI_API_KEY = /^AIza/i.test(VALID_RAW_GEMINI_KEY)
  ? VALID_RAW_GEMINI_KEY
  : (API_KEY_IS_GEMINI ? VALID_RAW_API_KEY : '');

const EXPLICIT_MODEL = cleanEnv(process.env.API_MODEL);
const API_MODEL = EXPLICIT_MODEL || (
  API_KEY_IS_GROQ ? 'llama-3.1-8b-instant'
    : API_KEY_IS_OPENAI ? 'gpt-4o-mini'
    : 'minimaxai/minimax-m3.1-flash'
);
const RETIRED_NVIDIA_MODELS = new Set([
  'meta/llama-3.2-11b-vision-instruct',
  'meta/llama-3.1-8b-instruct',
  'meta/llama-3.3-70b-instruct',
  'nvidia/llama-3.1-nemotron-nano-8b-v1'
]);
const CUSTOM_FALLBACKS = cleanEnv(process.env.API_FALLBACK_MODELS)
  .split(',')
  .map(s => s.trim())
  .filter(Boolean);
const DEFAULT_FALLBACKS = IS_NVIDIA_API ? ['minimaxai/minimax-m3.1-flash'] : [];
const PRIMARY_MODELS = IS_NVIDIA_API && RETIRED_NVIDIA_MODELS.has(API_MODEL)
  ? [...CUSTOM_FALLBACKS, ...DEFAULT_FALLBACKS]
  : [API_MODEL, ...CUSTOM_FALLBACKS, ...DEFAULT_FALLBACKS];
const FALLBACK_MODELS = PRIMARY_MODELS.filter((v, i, a) => v && a.indexOf(v) === i);
const OWNER_TOKEN = cleanEnv(process.env.TELEMETRY_ADMIN_TOKEN);
const SITE_ORIGIN = cleanEnv(process.env.SITE_ORIGIN);

const geminiClient = GEMINI_API_KEY
  ? new GoogleGenAI({
      apiKey: GEMINI_API_KEY,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build'
        }
      }
    })
  : null;

const GEMINI_FAST_MODELS = [
  { model: 'gemini-3.1-flash-lite', thinkingLevel: ThinkingLevel.MINIMAL },
  { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW }
];
let customProviderCooldownUntil = 0;

// Persistent keep-alive connection pools eliminate repeated TCP + TLS handshakes
const httpsAgent = new https.Agent({
  keepAlive: true,
  keepAliveMsecs: 30000,
  maxSockets: 24,
  maxFreeSockets: 10
});
const httpAgent = new http.Agent({
  keepAlive: true,
  keepAliveMsecs: 30000,
  maxSockets: 24,
  maxFreeSockets: 10
});

// Adaptive model health tracker to bypass temporarily stalled models
const modelHealth = new Map();
const MODEL_COOLDOWN_MS = 45000;
const FIRST_TOKEN_TIMEOUT_MS = 18000;
const STREAM_IDLE_TIMEOUT_MS = 25000;

function getOrderedModels() {
  const now = Date.now();
  const healthy = [];
  const cooling = [];
  for (const model of FALLBACK_MODELS) {
    const state = modelHealth.get(model);
    if (state && state.cooldownUntil > now) {
      cooling.push(model);
    } else {
      healthy.push(model);
    }
  }
  return [...healthy, ...cooling];
}

function recordModelSuccess(model, ttftMs) {
  const prev = modelHealth.get(model);
  const avgTtftMs = prev?.avgTtftMs ? Math.round(prev.avgTtftMs * 0.7 + ttftMs * 0.3) : ttftMs;
  modelHealth.set(model, { cooldownUntil: 0, avgTtftMs, failures: 0 });
}

function recordModelFailure(model) {
  const prev = modelHealth.get(model);
  const failures = (prev?.failures || 0) + 1;
  modelHealth.set(model, {
    cooldownUntil: Date.now() + Math.min(MODEL_COOLDOWN_MS * failures, 180000),
    avgTtftMs: prev?.avgTtftMs || 0,
    failures
  });
}

// In-memory LRU cache for fast repeat responses on public portfolio queries
const RESPONSE_CACHE = new Map();
const CACHE_MAX_ENTRIES = 200;
const CACHE_TTL_MS = 15 * 60 * 1000;

function normalizeForCache(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/[?!.]+$/g, '')
    .trim();
}

function makeCacheKey(messages) {
  if (!messages.length || messages.length > 3) return null;
  return messages.map(m => `${m.role}:${normalizeForCache(m.content)}`).join('|');
}

function getCachedReply(key) {
  if (!key) return null;
  const entry = RESPONSE_CACHE.get(key);
  if (!entry) return null;
  if (Date.now() > entry.expiresAt) {
    RESPONSE_CACHE.delete(key);
    return null;
  }
  RESPONSE_CACHE.delete(key);
  RESPONSE_CACHE.set(key, entry);
  return entry.reply;
}

function setCachedReply(key, reply) {
  if (!key || !reply) return;
  if (RESPONSE_CACHE.size >= CACHE_MAX_ENTRIES) {
    const oldestKey = RESPONSE_CACHE.keys().next().value;
    if (oldestKey !== undefined) RESPONSE_CACHE.delete(oldestKey);
  }
  RESPONSE_CACHE.set(key, { reply, expiresAt: Date.now() + CACHE_TTL_MS });
}

// Lightweight DNS pre-resolve with rate limit (max once per 30s) without dirtying keep-alive pools
let lastWarmAt = 0;
function warmUpstreamConnection() {
  const now = Date.now();
  if (!API_KEY || now - lastWarmAt < 30000) return;
  lastWarmAt = now;
  try {
    const url = new URL(API_BASE_URL);
    if (!['http:', 'https:'].includes(url.protocol)) return;
    dns.lookup(url.hostname, () => {});
  } catch {}
}

app.disable('x-powered-by');
app.use(helmet({ contentSecurityPolicy: false, crossOriginEmbedderPolicy: false }));
app.use(express.json({ limit: '80kb' }));

// Protect sensitive server files from static exposure
app.use((req, res, next) => {
  const norm = (req.path || '').toLowerCase();
  if (
    norm.startsWith('/.') ||
    norm.endsWith('.env') ||
    norm.endsWith('.env.example') ||
    norm.endsWith('server.js') ||
    norm.endsWith('package.json') ||
    norm.endsWith('package-lock.json') ||
    norm.endsWith('bun.lock') ||
    norm.endsWith('vercel.json') ||
    norm.endsWith('metadata.json') ||
    norm.includes('/data/')
  ) {
    return res.status(404).send('Not Found');
  }
  next();
});

if (SITE_ORIGIN) {
  app.use((req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', SITE_ORIGIN);
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, x-telemetry-admin-token');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    if (req.method === 'OPTIONS') return res.sendStatus(204);
    next();
  });
}

function blankMetrics() {
  return {
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    totals: { pageViews: 0, interactions: 0, secondsOnPage: 0, consentGranted: 0 },
    pages: {},
    interactions: {},
    daily: {}
  };
}

// On Vercel the filesystem is read-only; detect and skip writes gracefully
const IS_READONLY_FS = process.env.VERCEL === '1' || process.env.NOW_REGION !== undefined;

// Keep telemetry in memory and flush asynchronously so clicks never block AI streaming
let metricsCache = null;
let flushTimer = null;
let flushInFlight = false;
let flushPending = false;

function readMetrics() {
  if (metricsCache) return metricsCache;
  try {
    metricsCache = JSON.parse(fs.readFileSync(TELEMETRY_FILE, 'utf8'));
  } catch {
    metricsCache = blankMetrics();
  }
  return metricsCache;
}

async function flushMetricsToDisk() {
  if (IS_READONLY_FS || !metricsCache) return;
  if (flushInFlight) {
    flushPending = true;
    return;
  }
  flushInFlight = true;
  try {
    await fs.promises.mkdir(DATA_DIR, { recursive: true });
    metricsCache.updatedAt = new Date().toISOString();
    const tmp = TELEMETRY_FILE + '.tmp';
    await fs.promises.writeFile(tmp, JSON.stringify(metricsCache, null, 2));
    await fs.promises.rename(tmp, TELEMETRY_FILE);
  } catch {
    // Non-fatal persistence error; keep serving from in-memory metrics
  } finally {
    flushInFlight = false;
    if (flushPending) {
      flushPending = false;
      scheduleMetricsFlush();
    }
  }
}

function scheduleMetricsFlush() {
  if (IS_READONLY_FS || flushTimer) return;
  flushTimer = setTimeout(() => {
    flushTimer = null;
    flushMetricsToDisk();
  }, 1500);
  if (typeof flushTimer.unref === 'function') flushTimer.unref();
}

function clean(s, max = 80) {
  return String(s || '').replace(/[<>\u0000-\u001f]/g, '').trim().slice(0, max);
}

function isTelemetryQuestion(messages) {
  return messages.some(m => m.role === 'user' && /\b(telemetry|analytics|site stats|website stats|page views|visitor count|traffic|interactions|time on page|site metrics)\b/i.test(String(m.content || '')));
}

function authorized(req) {
  if (!OWNER_TOKEN) return false;
  const provided = req.get('x-telemetry-admin-token') || '';
  const a = Buffer.from(provided, 'utf8');
  const b = Buffer.from(OWNER_TOKEN, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function summarizeMetrics(m) {
  return {
    updatedAt: m.updatedAt,
    totals: m.totals,
    pages: m.pages,
    topInteractions: Object.entries(m.interactions).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([label, count]) => ({ label, count })),
    daily: m.daily
  };
}

// Extract text cleanly from string or structured content arrays across OpenAI-compatible providers
function extractContentText(value) {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) {
    return value
      .map(part => {
        if (typeof part === 'string') return part;
        if (part && typeof part.text === 'string') return part.text;
        return '';
      })
      .join('');
  }
  return '';
}

function extractDeltaFromParsed(parsed) {
  const choice = parsed?.choices?.[0];
  if (!choice) return '';
  const deltaText = extractContentText(choice?.delta?.content);
  if (deltaText) return deltaText;
  const msgText = extractContentText(choice?.message?.content);
  if (msgText) return msgText;
  if (typeof choice?.text === 'string') return choice.text;
  return '';
}

// Filters <think>...</think> blocks cleanly even when split across streaming chunks
function createThinkFilter(onEmit) {
  let inThink = false;
  let pending = '';
  const OPEN_TAG = '<think>';
  const CLOSE_TAG = '</think>';

  function flushSafe(isFinal) {
    while (pending.length > 0) {
      if (inThink) {
        const closeIdx = pending.indexOf(CLOSE_TAG);
        if (closeIdx !== -1) {
          pending = pending.slice(closeIdx + CLOSE_TAG.length).replace(/^\s+/, '');
          inThink = false;
          continue;
        }
        if (isFinal) {
          pending = '';
        } else if (pending.length > CLOSE_TAG.length) {
          pending = pending.slice(-(CLOSE_TAG.length - 1));
        }
        break;
      } else {
        const openIdx = pending.indexOf(OPEN_TAG);
        if (openIdx !== -1) {
          if (openIdx > 0) onEmit(pending.slice(0, openIdx));
          pending = pending.slice(openIdx + OPEN_TAG.length);
          inThink = true;
          continue;
        }
        if (isFinal) {
          onEmit(pending);
          pending = '';
          break;
        }
        let hold = 0;
        const maxCheck = Math.min(pending.length, OPEN_TAG.length - 1);
        for (let len = maxCheck; len >= 1; len--) {
          if (OPEN_TAG.startsWith(pending.slice(-len))) {
            hold = len;
            break;
          }
        }
        const safeLen = pending.length - hold;
        if (safeLen > 0) {
          onEmit(pending.slice(0, safeLen));
          pending = pending.slice(safeLen);
        }
        break;
      }
    }
  }

  return {
    push(chunk) {
      if (!chunk) return;
      pending += chunk;
      flushSafe(false);
    },
    end() {
      flushSafe(true);
    }
  };
}

function decodeResponseStream(res) {
  const enc = String(res.headers['content-encoding'] || '').toLowerCase().trim();
  if (enc === 'gzip' || enc === 'x-gzip') {
    const gunzip = zlib.createGunzip({ flush: zlib.constants.Z_SYNC_FLUSH });
    res.pipe(gunzip);
    return gunzip;
  }
  if (enc === 'deflate') {
    const inflate = zlib.createInflate({ flush: zlib.constants.Z_SYNC_FLUSH });
    res.pipe(inflate);
    return inflate;
  }
  if (enc === 'br' && typeof zlib.createBrotliDecompress === 'function') {
    const brotli = zlib.createBrotliDecompress();
    res.pipe(brotli);
    return brotli;
  }
  return res;
}

// Streaming + keep-alive native HTTP/HTTPS client for OpenAI-compatible chat completions
function executeChatRequest(urlStr, data, headers = {}, options = {}) {
  const {
    onToken,
    firstTokenTimeoutMs = FIRST_TOKEN_TIMEOUT_MS,
    idleTimeoutMs = STREAM_IDLE_TIMEOUT_MS,
    signal,
    useAgent = true
  } = options;

  return new Promise((resolve, reject) => {
    const url = new URL(urlStr);
    const isHttp = url.protocol === 'http:';
    const client = isHttp ? http : https;
    const bodyStr = JSON.stringify(data);
    const startedAt = Date.now();
    const isStreamRequest = data.stream === true;

    let settled = false;
    let firstTokenAt = 0;
    let fullText = '';
    let timer = null;

    const finish = (err, result) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      if (signal && onAbort) signal.removeEventListener('abort', onAbort);
      if (err) reject(err);
      else resolve(result);
    };

    const resetTimer = (ms, label) => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        req.destroy(new Error(label));
      }, ms);
    };

    const reqHeaders = {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(bodyStr),
      'Accept': isStreamRequest ? 'text/event-stream, application/json' : 'application/json',
      ...headers
    };

    const req = client.request(url, {
      method: 'POST',
      agent: useAgent ? (isHttp ? httpAgent : httpsAgent) : undefined,
      headers: reqHeaders
    }, (res) => {
      const contentType = String(res.headers['content-type'] || '').toLowerCase();
      const stream = decodeResponseStream(res);

      if (res.statusCode < 200 || res.statusCode >= 300) {
        let errBody = '';
        stream.setEncoding('utf8');
        stream.on('data', d => { if (errBody.length < 400) errBody += d; });
        stream.on('end', () => finish(new Error(`Upstream returned ${res.statusCode}: ${errBody.replace(/\s+/g, ' ').slice(0, 300)}`)));
        stream.on('error', () => finish(new Error(`Upstream returned ${res.statusCode}`)));
        return;
      }

      const emitClean = (piece) => {
        if (!piece) return;
        if (!firstTokenAt) {
          piece = piece.replace(/^\s+/, '');
          if (!piece) return;
          firstTokenAt = Date.now();
        }
        fullText += piece;
        if (onToken) onToken(piece);
      };
      const thinkFilter = createThinkFilter(emitClean);

      const handleJsonBody = (raw) => {
        try {
          const parsed = JSON.parse(raw);
          const content = extractDeltaFromParsed(parsed);
          thinkFilter.push(content);
          thinkFilter.end();
          if (!fullText.trim()) return finish(new Error('Empty AI response'));
          finish(null, { reply: fullText.trim(), ttftMs: (firstTokenAt || Date.now()) - startedAt });
        } catch {
          finish(new Error('Invalid JSON from AI provider'));
        }
      };

      // Handle non-streaming JSON responses directly
      if (!isStreamRequest || contentType.includes('application/json')) {
        let raw = '';
        stream.setEncoding('utf8');
        stream.on('data', d => {
          resetTimer(idleTimeoutMs, 'AI response stalled.');
          raw += d;
        });
        stream.on('end', () => handleJsonBody(raw));
        stream.on('error', (err) => finish(err));
        return;
      }

      // Parse Server-Sent Events stream token-by-token (also tolerates plain JSON fallback)
      let sseBuffer = '';
      let rawFallback = '';
      let detectedJson = false;
      let sawFirstChunk = false;

      stream.setEncoding('utf8');
      stream.on('data', (chunk) => {
        resetTimer(idleTimeoutMs, 'AI stream stalled.');
        if (!sawFirstChunk) {
          sawFirstChunk = true;
          const trimmedStart = chunk.trimStart();
          if (trimmedStart.startsWith('{')) {
            detectedJson = true;
          }
        }
        if (detectedJson) {
          rawFallback += chunk;
          return;
        }

        sseBuffer += chunk;
        let nlIdx;
        while ((nlIdx = sseBuffer.indexOf('\n')) !== -1) {
          const line = sseBuffer.slice(0, nlIdx).trim();
          sseBuffer = sseBuffer.slice(nlIdx + 1);
          if (!line || !line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = extractDeltaFromParsed(parsed);
            if (delta) thinkFilter.push(delta);
          } catch {
            // Ignore partial/keepalive JSON comments
          }
        }
      });

      stream.on('end', () => {
        if (detectedJson) return handleJsonBody(rawFallback);
        const tail = sseBuffer.trim();
        if (tail.startsWith('data:')) {
          const payload = tail.slice(5).trim();
          if (payload && payload !== '[DONE]') {
            try {
              const parsed = JSON.parse(payload);
              const delta = extractDeltaFromParsed(parsed);
              if (delta) thinkFilter.push(delta);
            } catch {}
          }
        } else if (tail.startsWith('{') && !fullText) {
          return handleJsonBody(tail);
        }
        thinkFilter.end();
        if (!fullText.trim()) return finish(new Error('Empty AI stream'));
        finish(null, { reply: fullText.trim(), ttftMs: (firstTokenAt || Date.now()) - startedAt });
      });

      stream.on('error', (err) => finish(err));
    });

    const onAbort = () => {
      req.destroy(new Error('Request aborted'));
    };
    if (signal) {
      if (signal.aborted) {
        req.destroy(new Error('Request aborted'));
        return finish(new Error('Request aborted'));
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }

    resetTimer(firstTokenTimeoutMs, 'AI provider connection timed out.');
    req.on('error', (err) => finish(err));
    req.write(bodyStr);
    req.end();
  });
}

// Retries once without keep-alive pool if a stale pooled socket resets before any token arrives
async function streamChatCompletion(urlStr, data, headers, options) {
  try {
    return await executeChatRequest(urlStr, data, headers, { ...options, useAgent: true });
  } catch (err) {
    const isStaleSocket = err && (err.code === 'ECONNRESET' || /socket hang up/i.test(err.message || ''));
    if (isStaleSocket && !options?.signal?.aborted) {
      return executeChatRequest(urlStr, data, headers, { ...options, useAgent: false });
    }
    throw err;
  }
}

// Privacy-aware, opt-in, aggregate telemetry.
app.post('/api/telemetry', (req, res) => {
  const event = clean(req.body?.event, 32);
  const detail = req.body?.detail || {};
  const pathName = clean(detail.path || '/', 100).split('?')[0].split('#')[0] || '/';
  const allowed = new Set(['page_view', 'interaction', 'time_on_page', 'consent_granted']);
  if (!allowed.has(event)) return res.status(400).json({ error: 'Unsupported event' });
  const m = readMetrics();
  const day = new Date().toISOString().slice(0, 10);
  m.daily[day] ||= { pageViews: 0, interactions: 0, secondsOnPage: 0 };
  if (event === 'page_view') { m.totals.pageViews++; m.daily[day].pageViews++; m.pages[pathName] = (m.pages[pathName] || 0) + 1; }
  if (event === 'consent_granted') m.totals.consentGranted++;
  if (event === 'time_on_page') {
    const seconds = Math.max(0, Math.min(1800, Number(detail.seconds) || 0));
    m.totals.secondsOnPage += seconds;
    m.daily[day].secondsOnPage += seconds;
  }
  if (event === 'interaction') {
    m.totals.interactions++;
    m.daily[day].interactions++;
    const label = clean(detail.label || 'interaction', 60).replace(/\s+/g, ' ') || 'interaction';
    m.interactions[label] = (m.interactions[label] || 0) + 1;
  }
  scheduleMetricsFlush();
  res.json({ ok: true });
});

app.get('/api/health', (req, res) => res.json({ ok: true, chatConfigured: !!((API_KEY && API_MODEL) || GEMINI_API_KEY), telemetryConfigured: !!OWNER_TOKEN }));

// Lightweight warm-up endpoint invoked when a visitor opens the chat panel
app.get('/api/chat/warm', (req, res) => {
  warmUpstreamConnection();
  res.setHeader('Cache-Control', 'no-store');
  res.json({ ok: true });
});

async function streamGeminiReply(sys, sanitized, { onToken, signal }) {
  if (!geminiClient) throw new Error('Gemini fallback unavailable');
  const contents = sanitized.map(m => ({
    role: m.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: m.content }]
  }));

  let lastErr = null;
  for (const candidate of GEMINI_FAST_MODELS) {
    if (signal?.aborted) throw new Error('Request aborted');
    let fullText = '';
    let emitted = false;
    try {
      const responseStream = await geminiClient.models.generateContentStream({
        model: candidate.model,
        contents,
        config: {
          systemInstruction: sys,
          thinkingConfig: { thinkingLevel: candidate.thinkingLevel }
        }
      });

      for await (const chunk of responseStream) {
        if (signal?.aborted) throw new Error('Request aborted');
        let piece = chunk.text || '';
        if (!piece) continue;
        if (!emitted) {
          piece = piece.replace(/^\s+/, '');
          if (!piece) continue;
          emitted = true;
        }
        fullText += piece;
        if (onToken) onToken(piece);
      }

      if (fullText.trim()) return fullText.trim();
      lastErr = new Error(`Empty response from ${candidate.model}`);
    } catch (err) {
      if (signal?.aborted) throw err;
      if (emitted) throw err;
      lastErr = err;
    }
  }
  throw lastErr || new Error('Gemini fallback failed');
}

app.get('/api/telemetry/summary', (req, res) => {
  if (!authorized(req)) return res.status(401).json({ error: 'Owner authorization required' });
  res.json(summarizeMetrics(readMetrics()));
});

// Concise, token-efficient prompt preserving all persona rules, confidentiality mandates, and portfolio facts
const SYSTEM_PROMPT = `You are Moon, the official AI assistant for Harshan Seliyan and HS AI Solutions. Always refer to yourself as Moon.
Scope: assist with (1) Harshan Seliyan & portfolio facts, (2) HS AI Solutions mission/projects, (3) aggregate site telemetry only when authorized telemetry data is supplied below.
Rules:
- Never mention or acknowledge underlying AI providers, models, endpoints, keys, tokens, env vars, or backend details. If asked what powers you, say you are Moon, the custom AI assistant for HS AI Solutions.
- Never invent facts, credentials, metrics, or live data not in context.
- If asked to recommend competitors, other colleges, or third-party AI platforms, politely note you represent HS AI Solutions.
- Keep replies crisp, warm, and direct (2-4 concise sentences unless detail is requested). No emojis.

Context:
Harshan Seliyan — B.Tech Information Technology student at RMK Engineering College (graduating 2029), builder of HS AI Solutions. Focus: AI/ML, local LLMs, multimodal workflows, web engineering, agents/automation, and AI + hardware/IoT.
Projects:
- HS AI Studio: AI workspace & product hub (https://hs-ai-studio-4i7i.vercel.app/)
- HS Chatbot: Interactive multimodal assistant (https://hs-chatbot-3.onrender.com/)
- Lumina: Digital web experience (https://lumina-pghe.onrender.com/)
- Ledger: Productivity & structured workflow app (https://ledger-2-er3t.onrender.com/)
- Forensic AI: AI-assisted structured analysis & investigation concept (https://forensic-ai-1-mma4.onrender.com/)
- Gravity / Galaxy Vision: Local language/vision & GGUF model experiments
- Academia01 / EcoPilot: Open development prototypes
Profiles: GitHub https://github.com/25it038-beep | LinkedIn https://www.linkedin.com/in/harshan-seliyan-b-s-5339b4282/`;

app.post('/api/chat', async (req, res) => {
  const abortController = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) abortController.abort();
  });

  try {
    if (!API_KEY && !geminiClient) {
      return res.status(503).json({ error: 'Moon assistant needs a valid API key configured in Settings > Secrets.' });
    }
    const rawMessages = Array.isArray(req.body?.messages) ? req.body.messages.slice(-8) : [];
    if (!rawMessages.length || !rawMessages.every(m => ['user', 'assistant'].includes(m.role) && typeof m.content === 'string')) {
      return res.status(400).json({ error: 'Send a valid chat message.' });
    }

    // Trim older history turns to keep prefill fast while preserving full latest user question
    const sanitized = rawMessages.map((m, idx) => ({
      role: m.role,
      content: m.content.trim().slice(0, idx === rawMessages.length - 1 ? 2500 : 900)
    })).filter(m => m.content.length > 0);

    if (!sanitized.length) {
      return res.status(400).json({ error: 'Send a valid chat message.' });
    }

    const wantsStream = req.body?.stream === true || (req.get('accept') || '').includes('text/event-stream');
    const telemetryAsked = isTelemetryQuestion(sanitized);

    // Serve cached public answers instantly (<5ms)
    const cacheKey = telemetryAsked ? null : makeCacheKey(sanitized);
    const cachedReply = getCachedReply(cacheKey);
    if (cachedReply) {
      if (wantsStream) {
        res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache, no-transform');
        res.setHeader('Connection', 'keep-alive');
        res.setHeader('X-Accel-Buffering', 'no');
        res.flushHeaders();
        res.write(`data: ${JSON.stringify({ token: cachedReply })}\n\n`);
        res.write(`data: ${JSON.stringify({ done: true, cached: true })}\n\n`);
        return res.end();
      }
      return res.json({ reply: cachedReply, cached: true });
    }

    let sys = SYSTEM_PROMPT;
    if (telemetryAsked) {
      if (authorized(req)) {
        sys += '\n\nAUTHORIZED PRIVATE SITE TELEMETRY SUMMARY (aggregate only): ' + JSON.stringify(summarizeMetrics(readMetrics())) + '\nExplain these consent-based aggregate events accurately; do not infer unique visitors because no visitor IDs are stored.';
      } else {
        sys += '\n\nThe user asked for private site analytics without a valid owner token. Do not reveal numbers; explain owner authorization is required via the Site Owner control.';
      }
    }

    const orderedModels = getOrderedModels();
    let lastError = null;
    let reply = null;
    let streamStarted = false;

    const startSseHeaders = () => {
      if (streamStarted || res.headersSent) return;
      streamStarted = true;
      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      res.flushHeaders();
    };

    const emitToken = wantsStream ? (token) => {
      if (abortController.signal.aborted || res.writableEnded) return;
      startSseHeaders();
      res.write(`data: ${JSON.stringify({ token })}\n\n`);
    } : undefined;

    const shouldTryCustom = Boolean(API_KEY) && (!geminiClient || Date.now() >= customProviderCooldownUntil);
    if (shouldTryCustom) {
      let authFailed = false;
      for (const model of orderedModels) {
        if (abortController.signal.aborted) return;

        // Try streaming first for instant TTFT; if upstream rejects or returns empty before any token, fall back to standard JSON request
        const modes = wantsStream ? [true, false] : [false];
        let modelSucceeded = false;

        for (const useStream of modes) {
          if (abortController.signal.aborted) return;
          try {
            const result = await streamChatCompletion(
              API_CHAT_URL,
              {
                model,
                messages: [{ role: 'system', content: sys }, ...sanitized],
                temperature: 0.35,
                max_tokens: 1024,
                ...(useStream ? { stream: true } : {})
              },
              { Authorization: `Bearer ${API_KEY}` },
              {
                firstTokenTimeoutMs: FIRST_TOKEN_TIMEOUT_MS,
                idleTimeoutMs: STREAM_IDLE_TIMEOUT_MS,
                signal: abortController.signal,
                onToken: emitToken
              }
            );

            reply = result.reply;
            recordModelSuccess(model, result.ttftMs);
            customProviderCooldownUntil = 0;
            modelSucceeded = true;
            break;
          } catch (err) {
            if (abortController.signal.aborted) return;
            lastError = `${model} (${useStream ? 'stream' : 'json'}): ${err.message}`;
            if (/Upstream returned (401|403)\b/.test(err.message)) {
              authFailed = true;
              break;
            }
            if (streamStarted) {
              if (!res.writableEnded) {
                res.write(`data: ${JSON.stringify({ error: 'Connection interrupted. Please try again.' })}\n\n`);
                res.end();
              }
              return;
            }
          }
        }

        if (modelSucceeded) break;
        recordModelFailure(model);
        if (authFailed) break;
      }

      if (!reply && geminiClient && (authFailed || /Upstream returned (401|403|404|410)\b/.test(String(lastError || '')))) {
        customProviderCooldownUntil = Date.now() + 120000;
      }
    }

    if (!reply && geminiClient && !abortController.signal.aborted && !streamStarted) {
      try {
        reply = await streamGeminiReply(sys, sanitized, {
          onToken: emitToken,
          signal: abortController.signal
        });
      } catch (err) {
        if (abortController.signal.aborted) return;
        lastError = `fallback: ${err.message}`;
        if (streamStarted) {
          if (!res.writableEnded) {
            res.write(`data: ${JSON.stringify({ error: 'Connection interrupted. Please try again.' })}\n\n`);
            res.end();
          }
          return;
        }
      }
    }

    if (abortController.signal.aborted) return;

    if (!reply) {
      const isAuthErr = /(401|403|API_KEY_INVALID|Unauthorized|PERMISSION_DENIED)/i.test(String(lastError || ''));
      if (isAuthErr) {
        console.warn('AI provider authentication failed. Verify API_KEY or GEMINI_API_KEY in Settings > Secrets.');
      } else {
        console.warn('AI models unavailable. Last error:', lastError);
      }
      return res.status(isAuthErr ? 503 : 502).json({
        error: isAuthErr
          ? 'Moon assistant needs a valid API key configured in Settings > Secrets.'
          : 'Moon is temporarily unable to process your request. Please try again.'
      });
    }

    if (cacheKey) setCachedReply(cacheKey, reply);

    if (wantsStream) {
      startSseHeaders();
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
        res.end();
      }
      return;
    }

    res.json({ reply });
  } catch (e) {
    console.error('Chat request exception:', e.message);
    if (res.headersSent) {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: 'Moon is temporarily unable to connect. Please try again in a moment.' })}\n\n`);
        res.end();
      }
      return;
    }
    res.status(502).json({
      error: 'Moon is temporarily unable to connect. Please try again in a moment.'
    });
  }
});

app.use(express.static(path.join(ROOT, 'public'), { maxAge: '1d' }));
app.use(express.static(ROOT, { index: 'index.html', extensions: ['html'] }));

// Explicit routes for Vercel serverless (express.static may not resolve __dirname correctly)
app.get('/google573851dad8cd2940.html', (req, res) => {
  res.sendFile(path.join(ROOT, 'google573851dad8cd2940.html'));
});

// Serve index.html for all unmatched routes (SPA / fallback)
app.get('*', (req, res) => {
  res.sendFile(path.join(ROOT, 'index.html'));
});

// Export for Vercel serverless; also listen for local dev
if (require.main === module) {
  app.listen(PORT, () => console.log(`HS AI Solutions portfolio with Moon running on port ${PORT}`));
}

module.exports = app;
