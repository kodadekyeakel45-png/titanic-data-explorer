/**
 * api.js — 后端通信服务层
 * 封装所有与 FastAPI 后端的 HTTP 和 WebSocket 交互
 */

const BASE_URL = '/api';

// ─────────────────────────────────────────────
// HTTP API
// ─────────────────────────────────────────────

/**
 * 健康检查
 */
export async function healthCheck() {
  const res = await fetch(`${BASE_URL}/health`);
  if (!res.ok) throw new Error('Backend unreachable');
  return res.json();
}

/**
 * 发送用户查询（HTTP POST）
 * @param {string|null} sessionId - 会话ID，null 时由后端自动创建
 * @param {string} query - 用户输入
 * @param {Array}  history - 历史对话 [{role, content}]
 * @returns {Promise<{session_id, text_response, artifacts, status}>}
 */
export async function sendQuery(sessionId, query, history = []) {
  const body = { query, history };
  if (sessionId) body.session_id = sessionId;

  const res = await fetch(`${BASE_URL}/v1/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

/**
 * 获取会话中所有 DataFrame 列表
 */
export async function listDataframes(sessionId) {
  const res = await fetch(`${BASE_URL}/v1/session/${sessionId}/dataframes`);
  if (!res.ok) throw new Error('Failed to list dataframes');
  return res.json();
}

/**
 * 预览指定 DataFrame（前 N 行）
 */
export async function previewDataframe(sessionId, dfId, rows = 10) {
  const res = await fetch(
    `${BASE_URL}/v1/session/${sessionId}/dataframe/${dfId}/preview?rows=${rows}`
  );
  if (!res.ok) throw new Error('Failed to preview dataframe');
  return res.json();
}

// ─────────────────────────────────────────────
// WebSocket API
// ─────────────────────────────────────────────

/**
 * 建立 WebSocket 连接
 *
 * @param {object} handlers
 *   - onSession(sessionId)   — 连接建立后收到 session_id
 *   - onStatus(status)       — 处理中状态
 *   - onResult(data)         — 最终结果
 *   - onArtifact(data)       — 单个制品（图表等）
 *   - onError(error)         — 错误
 *   - onClose()              — 连接关闭
 *
 * @returns {{ send(query, sessionId, history), close() }}
 */
export function connectWebSocket(handlers = {}) {
  const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${protocol}://${window.location.host}/api/v1/ws`);

  ws.onopen = () => {
    console.log('[WS] Connected');
  };

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case 'session':
          handlers.onSession?.(msg.session_id);
          break;
        case 'status':
          handlers.onStatus?.(msg.status);
          break;
        case 'result':
          handlers.onResult?.(msg.data);
          break;
        case 'artifact':
          handlers.onArtifact?.(msg.data);
          break;
        case 'error':
          handlers.onError?.(msg.error);
          break;
        default:
          console.warn('[WS] Unknown message type:', msg.type);
      }
    } catch (e) {
      console.error('[WS] Parse error', e);
    }
  };

  ws.onerror = (e) => {
    console.error('[WS] Error', e);
    handlers.onError?.('WebSocket connection error');
  };

  ws.onclose = () => {
    console.log('[WS] Closed');
    handlers.onClose?.();
  };

  return {
    /** 发送一条查询消息 */
    send(query, sessionId, history = []) {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ query, session_id: sessionId, history }));
      }
    },
    close() {
      ws.close();
    },
    get readyState() {
      return ws.readyState;
    },
  };
}

// ─────────────────────────────────────────────
// 工具函数
// ─────────────────────────────────────────────

/**
 * 从后端 result 中提取统计数据，用于更新左侧统计面板
 * 兼容 stats_agent 返回的各种格式
 */
export function extractStatsData(result) {
  if (!result) return null;
  // stats_agent 可能返回 { stats_data: {...} } 或直接就是 describe 等数据
  const statsData = result.stats_data || result;
  
  if (statsData.describe || statsData.missing_values) {
    return {
      describe: statsData.describe || statsData,
      missing: result.missing_values || null,
      insight: result.insight || '',
    };
  }
  return null;
}

/**
 * 从后端 result 中提取模型指标，用于更新模型面板
 */
export function extractModelMetrics(result) {
  if (!result) return null;
  // model_agent 可能直接在 result 中返回 metrics，而不是包在 result.model_metrics 里
  const m = result.metrics || (result.model_metrics && result.model_metrics.metrics);
  if (!m) return null;

  return {
    modelType: result.model_type || 'rf',
    metrics: m,
    cvMean: result.cv_mean,
    cvStd: result.cv_std,
    confusionMatrix: result.confusion_matrix || [],
    featureImportance: result.feature_importance || {},
    confusionMatrixImage: result.confusion_matrix_image || null,
    interpretation: result.interpretation || '',
  };
}

/**
 * 将 base64 图片数据转换为可显示的 src
 */
export function base64ToSrc(base64) {
  return `data:image/png;base64,${base64}`;
}
