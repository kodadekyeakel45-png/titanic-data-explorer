import React, { useState, useEffect, useRef, useCallback } from 'react';
import { BarChart, Bar, LineChart, Line, ScatterChart, Scatter, ZAxis, PieChart, Pie, Cell, ComposedChart, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer } from 'recharts';
import './index.css';
import {
  healthCheck,
  sendQuery,
  extractStatsData,
  extractModelMetrics,
  base64ToSrc,
} from './api.js';

// ─── 前端 SVG 热力图组件 ───
function HeatmapChart({ data }) {
  const { columns = [], matrix = [], title = '特征相关性热力图' } = data;
  const [tooltip, setTooltip] = useState(null);
  const n = columns.length;
  if (n === 0) return null;

  // 色值映射：赛博朋克风格（正相关→霓虹粉红，0→深邃背景，负相关→青色）
  function corrToColor(v) {
    const c = Math.max(-1, Math.min(1, v));
    if (c >= 0) {
      // 0 到 1: background (13,13,26) 到 粉红 (255, 45, 85)
      const r = Math.round(13 + (255 - 13) * c);
      const g = Math.round(13 + (45 - 13) * c);
      const b = Math.round(26 + (85 - 26) * c);
      return `rgb(${r}, ${g}, ${b})`;
    } else {
      // 0 到 -1: background (13,13,26) 到 青色 (0, 209, 255)
      const t = -c;
      const r = Math.round(13 + (0 - 13) * t);
      const g = Math.round(13 + (209 - 13) * t);
      const b = Math.round(26 + (255 - 26) * t);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }

  const CELL = 54;
  const LABEL_W = 84;
  const LABEL_H = 84;
  const LEGEND_W = 16;
  const LEGEND_H = n * CELL;
  const totalW = LABEL_W + n * CELL + 36 + LEGEND_W;
  const totalH = LABEL_H + n * CELL + 40; // 增加底部留白

  return (
    <div className="custom-scroll" style={{ width: '100%', maxHeight: '420px', overflow: 'auto', paddingRight: '12px', paddingBottom: '12px' }}>
      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)', marginBottom: 8, letterSpacing: 1 }}>
        {title}
      </div>
      <svg
        width={totalW}
        height={totalH}
        style={{ display: 'block', margin: '0 auto', maxWidth: 'none' }}
        onMouseLeave={() => setTooltip(null)}
      >
        {/* 列标签（顶部，旋转）*/}
        {columns.map((col, j) => (
          <text key={`col-${j}`}
            x={LABEL_W + j * CELL + CELL / 2} y={LABEL_H - 12}
            fontSize={11} fill={tooltip?.j === j ? "#fff" : "#8892b0"} fontWeight={tooltip?.j === j ? 600 : 400} textAnchor="start"
            transform={`rotate(-40, ${LABEL_W + j * CELL + CELL / 2}, ${LABEL_H - 12})`}
            fontFamily="var(--font-mono)"
            style={{ transition: 'all 0.2s', cursor: 'default' }}
          >{col}</text>
        ))}
        {/* 行标签（左侧）*/}
        {columns.map((col, i) => (
          <text key={`row-${i}`}
            x={LABEL_W - 12} y={LABEL_H + i * CELL + CELL / 2 + 4}
            fontSize={11} fill={tooltip?.i === i ? "#fff" : "#8892b0"} fontWeight={tooltip?.i === i ? 600 : 400} textAnchor="end"
            fontFamily="var(--font-mono)"
            style={{ transition: 'all 0.2s', cursor: 'default' }}
          >{col}</text>
        ))}
        {/* 色块矩阵 */}
        {matrix.map((row, i) =>
          row.map((val, j) => {
            const cx = LABEL_W + j * CELL;
            const cy = LABEL_H + i * CELL;
            const isHovered = tooltip?.i === i && tooltip?.j === j;
            return (
              <g key={`${i}-${j}`} onMouseEnter={() => setTooltip({ i, j, val })}>
                <rect x={cx + 2} y={cy + 2} width={CELL - 4} height={CELL - 4}
                  fill={corrToColor(val)} rx={4}
                  stroke={isHovered ? '#fff' : 'rgba(255,255,255,0.05)'} 
                  strokeWidth={isHovered ? 1.5 : 1}
                  style={{ transition: 'all 0.2s', cursor: 'crosshair' }}
                />
                <text x={cx + CELL / 2} y={cy + CELL / 2 + 4}
                  fontSize={10} fontWeight={isHovered ? 800 : 500}
                  fill={Math.abs(val) > 0.4 ? '#fff' : 'rgba(255,255,255,0.5)'}
                  textAnchor="middle" fontFamily="var(--font-mono)"
                  style={{ pointerEvents: 'none', transition: 'all 0.2s' }}
                >{val.toFixed(2)}</text>
              </g>
            );
          })
        )}
        {/* 图例色条 */}
        <defs>
          <linearGradient id="hm-legend" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="rgb(255,45,85)" />
            <stop offset="50%" stopColor="rgb(13,13,26)" />
            <stop offset="100%" stopColor="rgb(0,209,255)" />
          </linearGradient>
        </defs>
        <rect x={LABEL_W + n * CELL + 12} y={LABEL_H} width={LEGEND_W} height={LEGEND_H} fill="url(#hm-legend)" rx={4} stroke="rgba(255,255,255,0.05)" strokeWidth={1} />
        <text x={LABEL_W + n * CELL + 12 + LEGEND_W / 2} y={LABEL_H - 6} fontSize={9} fill="#8892b0" textAnchor="middle" fontFamily="var(--font-mono)">1.0</text>
        <text x={LABEL_W + n * CELL + 12 + LEGEND_W / 2} y={LABEL_H + LEGEND_H / 2 + 4} fontSize={9} fill="#8892b0" textAnchor="middle" fontFamily="var(--font-mono)">0</text>
        <text x={LABEL_W + n * CELL + 12 + LEGEND_W / 2} y={LABEL_H + LEGEND_H + 16} fontSize={9} fill="#8892b0" textAnchor="middle" fontFamily="var(--font-mono)">-1.0</text>
        {/* Tooltip */}
        {tooltip && (
          <g style={{ pointerEvents: 'none' }}>
            <rect
              x={LABEL_W + tooltip.j * CELL + CELL / 2 - 58}
              y={LABEL_H + tooltip.i * CELL - 36}
              width={116} height={26} rx={4}
              fill="rgba(13, 13, 26, 0.95)" stroke="var(--cyan)" strokeWidth={1}
              filter="drop-shadow(0 4px 6px rgba(0,0,0,0.5))"
            />
            <text
              x={LABEL_W + tooltip.j * CELL + CELL / 2}
              y={LABEL_H + tooltip.i * CELL - 18}
              fontSize={11} fill="var(--cyan)" textAnchor="middle" fontFamily="var(--font-mono)" fontWeight={600}
            >
              {columns[tooltip.i]} × {columns[tooltip.j]}: {tooltip.val.toFixed(3)}
            </text>
          </g>
        )}
      </svg>
    </div>
  );
}

// ─── 初始欢迎消息 ───
const WELCOME_MSG = {
  id: 'msg-0', role: 'ai', time: '', meta: 'SYSTEM',
  content: `正在连接后端服务... <br><br>连接成功后，你可以：<br>
    ① 数据统计摘要（均值/方差/分布）<br>
    ② 可视化分析（分布图/箱线图/热力图）<br>
    ③ 训练模型预测 <code>Survived</code> 变量<br><br>
    请在右侧输入你的分析指令。`,
};

const DEFAULT_STATS = { totalRows: '—', survived: '—', survivalPct: '—', avgAge: '—', avgFare: '—', columns: [] };
const DEFAULT_MODEL = { modelType: '—', accuracy: null, f1: null, auc: null, confusionMatrix: [], featureImportance: [], confusionMatrixImage: null };
const COLOR_MAP = ['cyan', 'amber', 'green', 'red', 'cyan', 'amber', 'green'];

// ====== 本地自动渲染 Recharts 的组件 ======
function NativeChart({ type, data, meta }) {
  const COLORS = ['#00d1ff', '#ffb800', '#00ff9d', '#ff0055', '#bb00ff', '#ffff00'];
  if (!data || data.length === 0) return <div style={{ color: 'var(--red)', padding: 20 }}>No Data Available</div>;

  const styleProps = {
    grid: { strokeDasharray: "3 3", stroke: "#222", vertical: false },
    xAxis: { stroke: "#666", tick: { fill: '#aaa', fontSize: 12 }, axisLine: { stroke: '#444' }, tickLine: false },
    yAxis: { stroke: "#666", tick: { fill: '#aaa', fontSize: 12 }, axisLine: false, tickLine: false },
    tooltip: { cursor: { fill: '#ffffff08' }, contentStyle: { backgroundColor: 'rgba(13,13,26,0.9)', border: '1px solid var(--border)', color: '#fff', borderRadius: '4px', boxShadow: '0 4px 12px rgba(0,0,0,0.5)' }, itemStyle: { color: 'var(--cyan)' } }
  };

  if (type === 'histogram' || type === 'bar') {
    const keys = Object.keys(data[0]).filter(k => k !== 'name');
    const isHistogram = type === 'histogram';
    return (
      <div style={{ width: '100%', height: 230, paddingTop: '10px' }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 10, left: -10, bottom: 0 }} barCategoryGap={isHistogram ? "2%" : "15%"}>
            <CartesianGrid {...styleProps.grid} />
            <XAxis dataKey="name" {...styleProps.xAxis} tick={{ fill: '#8892b0', fontSize: 10 }} />
            <YAxis {...styleProps.yAxis} tick={{ fill: '#8892b0', fontSize: 10 }} />
            <RechartsTooltip {...styleProps.tooltip} />
            {keys.length > 1 && <Legend wrapperStyle={{ paddingTop: '5px' }} />}
            {keys.map((k, i) => (
              <Bar key={k} dataKey={k} fill={COLORS[i % COLORS.length]} radius={isHistogram ? [2, 2, 0, 0] : [4, 4, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    );
  }

  if (type === 'pie') {
    return (
      <div style={{ width: '100%', height: 300 }}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie data={data} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={60} outerRadius={100} label={{ fill: '#aaa', fontSize: 12 }} paddingAngle={2}>
              {data.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} stroke="rgba(255,255,255,0.1)" />
              ))}
            </Pie>
            <RechartsTooltip {...styleProps.tooltip} />
            <Legend wrapperStyle={{ paddingTop: '10px' }} />
          </PieChart>
        </ResponsiveContainer>
      </div>
    );
  }

  if (type === 'scatter') {
    const xKey = meta?.x || Object.keys(data[0]).find(k => k !== 'hue' && k !== 'y');
    const yKey = meta?.y || Object.keys(data[0]).find(k => k !== 'hue' && k !== xKey);
    const hues = [...new Set(data.map(d => d.hue).filter(Boolean))];
    
    return (
      <div style={{ width: '100%', height: 300, paddingTop: '20px' }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
            <CartesianGrid {...styleProps.grid} />
            <XAxis dataKey={xKey} type="number" name={xKey} {...styleProps.xAxis} />
            <YAxis dataKey={yKey} type="number" name={yKey} {...styleProps.yAxis} />
            <ZAxis range={[30, 90]} />
            <RechartsTooltip {...styleProps.tooltip} cursor={{ strokeDasharray: '3 3' }} />
            <Legend wrapperStyle={{ paddingTop: '10px' }} />
            {hues.length > 0 ? hues.map((hue, i) => (
              <Scatter key={hue} name={hue} data={data.filter(d => d.hue === hue)} fill={COLORS[i % COLORS.length]} />
            )) : <Scatter name="数据" data={data} fill={COLORS[0]} />}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    );
  }

  if (type === 'survival_analysis') {
    return (
      <div style={{ width: '100%', height: 300, paddingTop: '20px' }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data}>
            <CartesianGrid {...styleProps.grid} />
            <XAxis dataKey="name" {...styleProps.xAxis} />
            <YAxis yAxisId="left" {...styleProps.yAxis} />
            <YAxis yAxisId="right" orientation="right" {...styleProps.yAxis} />
            <RechartsTooltip {...styleProps.tooltip} />
            <Legend wrapperStyle={{ paddingTop: '10px' }} />
            <Bar yAxisId="right" dataKey="count" fill="rgba(255,193,7,0.3)" name="乘客数" radius={[2, 2, 0, 0]} />
            <Line yAxisId="left" type="monotone" dataKey="survival_rate" stroke="#00e5ff" strokeWidth={3} dot={{ r: 4, fill: '#00e5ff', stroke: '#000' }} name="生存率" />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    );
  }

  if (type === 'boxplot') {
    // 简易替代方案：用 ComposedChart 表达分布的关键分位数
    return (
      <div style={{ width: '100%', height: 300, paddingTop: '20px' }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data}>
            <CartesianGrid {...styleProps.grid} />
            <XAxis dataKey="name" {...styleProps.xAxis} />
            <YAxis {...styleProps.yAxis} domain={['auto', 'auto']} />
            <RechartsTooltip {...styleProps.tooltip} />
            <Legend wrapperStyle={{ paddingTop: '10px' }} />
            <Bar dataKey="median" fill={COLORS[0]} name="中位数" />
            <Line type="monotone" dataKey="q1" stroke={COLORS[1]} strokeWidth={2} dot={false} name="25%位" />
            <Line type="monotone" dataKey="q3" stroke={COLORS[2]} strokeWidth={2} dot={false} name="75%位" />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    );
  }

  return <div style={{ color: '#fff', padding: 20 }}>Unsupported chart type: {type}</div>;
}

export default function App() {
  const [activeTab, setActiveTab] = useState('stats');
  const [clock, setClock] = useState('--:--:--');
  const [isConnected, setIsConnected] = useState(false);
  const [isChecking, setIsChecking] = useState(true);
  const [sessionId, setSessionId] = useState(() => sessionStorage.getItem('titanic_session_id') || null);
  const [messages, setMessages] = useState([{ ...WELCOME_MSG, time: new Date().toTimeString().slice(0, 8) }]);
  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [history, setHistory] = useState([]);
  const [statsData, setStatsData] = useState(DEFAULT_STATS);
  const [chartImages, setChartImages] = useState([]);
  const [modelData, setModelData] = useState(DEFAULT_MODEL);
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    const timer = setInterval(() => setClock(new Date().toTimeString().slice(0, 8)), 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages]);

  const addMessage = useCallback((msg) => {
    setMessages(prev => [...prev, { id: `msg-${Date.now()}-${Math.random()}`, time: new Date().toTimeString().slice(0, 8), ...msg }]);
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      setIsChecking(true);
      try {
        await healthCheck();
        if (cancelled) return;
        setIsConnected(true);
        setMessages([{
          id: 'msg-0', role: 'ai', time: new Date().toTimeString().slice(0, 8), meta: 'SYSTEM · 已连接',
          content: `后端服务已连接 ✔<br><br>已加载 <code>titanic_cleaned.csv</code>，共 <strong>891 行 × 12 列</strong>。<br><br>
            我可以帮你：<br>① 数据统计摘要（均值/方差/分布）<br>② 可视化分析（分布图/箱线图/热力图）<br>③ 训练模型预测 <code>Survived</code> 变量<br><br>请告诉我你想探索什么？`,
        }]);
      } catch (err) {
        if (cancelled) return;
        setIsConnected(false);
        setMessages([{
          id: 'msg-0', role: 'ai', time: new Date().toTimeString().slice(0, 8), meta: 'SYSTEM · 连接失败',
          content: `⚠️ 无法连接后端 (<code>localhost:8000</code>)。<br><br>请确认后端服务已启动：<br><code>uvicorn app.main:app --reload --port 8000</code>`,
        }]);
      } finally {
        if (!cancelled) setIsChecking(false);
      }
    }
    init();
    return () => { cancelled = true; };
  }, []);

  // ── 处理后端返回的制品 ──
  // chart_data → 自动写入左侧图表面板（唯一路径，不挂按钮）
  // image      → 仅挂「查看图表」按钮，点击时才写入面板
  // heatmap_data → 仅挂「查看热力图」按钮，点击时才写入面板
  const handleArtifacts = useCallback((artifacts, resultData) => {
    if ((!artifacts || artifacts.length === 0) && !resultData) return;

    const newImages = [];
    if (artifacts && artifacts.length > 0) {
      for (const artifact of artifacts) {
        if (artifact.type === 'chart_data' && artifact.data) {
          newImages.push({
            type: 'native',
            data: artifact.data,
            title: artifact.metadata?.title || '原生图表',
            metadata: artifact.metadata || {},
            // dedup key: column+chart_type
            _key: `${artifact.metadata?.column || artifact.metadata?.feature || artifact.metadata?.title}_${artifact.metadata?.chart_type || 'chart'}`,
          });
        }
        // image 类型 → 不在此处自动加入，只挂消息按钮
        // heatmap_data → 不在此处自动加入，只挂消息按钮
      }
    }

    if (newImages.length > 0) {
      setChartImages(prev => {
        // 按 _key 去重：把旧的同 key 项全部替换掉
        const filtered = prev.filter(p => !newImages.some(n => n._key && n._key === p._key));
        return [...newImages, ...filtered].slice(0, 10);
      });
      setActiveTab('charts');
    }

    if (resultData) {
      const modelMetrics = extractModelMetrics(resultData);
      if (modelMetrics && modelMetrics.metrics && Object.keys(modelMetrics.metrics).length > 0) {
        const m = modelMetrics.metrics;
        setModelData({
          modelType: modelMetrics.modelType,
          accuracy: m.accuracy != null ? Math.round(m.accuracy * 100) : null,
          f1: m.f1_score != null ? Math.round(m.f1_score * 100) : null,
          auc: m.roc_auc != null ? Math.round(m.roc_auc * 100) : null,
          confusionMatrix: modelMetrics.confusionMatrix,
          featureImportance: modelMetrics.featureImportance,
          confusionMatrixImage: modelMetrics.confusionMatrixImage,
          cvMean: modelMetrics.cvMean,
          cvStd: modelMetrics.cvStd,
        });
        setActiveTab('model');
      }
    }

    if (resultData) {
      const sd = extractStatsData(resultData);
      if (sd && sd.describe && Object.keys(sd.describe).length > 0) {
        const cols = Object.entries(sd.describe).map(([col, stats]) => ({
          col, mean: stats.mean?.toFixed(2) ?? '—', std: stats.std?.toFixed(2) ?? '—',
          min: stats.min?.toFixed(2) ?? '—', max: stats.max?.toFixed(2) ?? '—', nullPct: '—',
        }));
        if (cols.length > 0) { setStatsData(prev => ({ ...prev, columns: cols })); setActiveTab('stats'); }
      }
    }
  }, []);

  const escapeAndFormat = (text) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\n/g, '<br>');

  const handleSendMessage = useCallback(async (textOverride) => {
    const text = (textOverride !== undefined ? textOverride : inputValue).trim();
    if (!text || isSending) return;
    const userTime = new Date().toTimeString().slice(0, 8);
    addMessage({ role: 'user', content: text });
    setInputValue('');
    if (textareaRef.current) textareaRef.current.style.height = 'auto';
    setIsSending(true);
    const typingId = `typing-${Date.now()}`;
    setMessages(prev => [...prev, { id: typingId, role: 'typing', time: userTime }]);
    try {
      const resp = await sendQuery(sessionId, text, history);
      if (resp.session_id) { setSessionId(resp.session_id); sessionStorage.setItem('titanic_session_id', resp.session_id); }
      setMessages(prev => prev.filter(m => m.id !== typingId));
      const aiTime = new Date().toTimeString().slice(0, 8);
      addMessage({
        role: 'ai', time: aiTime, meta: `qwen-plus · ${aiTime}`,
        content: escapeAndFormat(resp.text_response || '分析完成。'),
        artifacts: resp.artifacts || [],
      });
      setHistory(prev => [...prev, { role: 'user', content: text }, { role: 'assistant', content: resp.text_response || '' }].slice(-20));
      handleArtifacts(resp.artifacts, resp.result);
    } catch (err) {
      setMessages(prev => prev.filter(m => m.id !== typingId));
      addMessage({ role: 'ai', meta: 'ERROR', content: `<span style="color:var(--red)">⚠ 请求失败：</span> ${err.message}` });
    } finally {
      setIsSending(false);
    }
  }, [inputValue, isSending, sessionId, history, addMessage, handleArtifacts]);

  const handleKey = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSendMessage(); } };
  const autoResize = (el) => { el.style.height = 'auto'; el.style.height = Math.min(el.scrollHeight, 100) + 'px'; };

  return (
    <>
      {/* ── HEADER ── */}
      <header className="header">
        <div className="header-logo">TITANIC<span>·</span>EXPLORER</div>
        <div className="header-divider" />
        <div className="header-meta">
          <div className="meta-item"><div className={`dot ${isConnected ? '' : 'red'}`} />titanic_cleaned.csv</div>
          <div className="meta-item"><div className="dot amber" />{statsData.totalRows !== '—' ? `${statsData.totalRows} rows` : '891 rows'} · 12 cols</div>
          <div className="meta-item"><div className={`dot ${isConnected ? '' : 'red'}`} />qwen-plus · {isConnected ? 'active' : 'offline'}</div>
        </div>
        <div className="header-status">
          <div className="status-badge" style={{ color: isConnected ? 'var(--green)' : 'var(--red)' }}>
            {isChecking ? 'CONNECTING...' : isConnected ? 'SESSION_LIVE' : 'OFFLINE'}
          </div>
          <div className="status-badge">{clock}</div>
        </div>
      </header>

      <main className="main">
        {/* ═══════════ 左侧面板 ═══════════ */}
        <div className="left-side">
          {/* 标签页 */}
          <div className="panel-tabs">
            <button className={`tab-btn ${activeTab === 'stats' ? 'active' : ''}`} onClick={() => setActiveTab('stats')}>
              <svg className="tab-icon" viewBox="0 0 16 16" fill="currentColor"><rect x="1" y="10" width="3" height="5"/><rect x="5" y="7" width="3" height="8"/><rect x="9" y="4" width="3" height="11"/><rect x="13" y="1" width="3" height="14"/></svg>
              数据摘要<span className="tab-count">12</span>
            </button>
            <button className={`tab-btn ${activeTab === 'charts' ? 'active' : ''}`} onClick={() => setActiveTab('charts')}>
              <svg className="tab-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"><circle cx="8" cy="8" r="6"/><path d="M8 2v6l4 2"/></svg>
              可视化<span className="tab-count">{chartImages.length || 4}</span>
            </button>
            <button className={`tab-btn ${activeTab === 'model' ? 'active' : ''}`} onClick={() => setActiveTab('model')}>
              <svg className="tab-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"><polygon points="8,1 15,5 15,11 8,15 1,11 1,5"/><circle cx="8" cy="8" r="2.5"/></svg>
              模型面板<span className="tab-count">{modelData.accuracy ? `${modelData.accuracy}%` : 'RF'}</span>
            </button>
          </div>

          {/* ── 数据摘要面板 ── */}
          <div className={`panel-content ${activeTab === 'stats' ? 'active' : ''}`} id="panel-stats">
            <div className="card">
              <div className="card-corner tl"/><div className="card-corner tr"/>
              <div className="card-corner bl"/><div className="card-corner br"/>
              <div className="card-header">
                <div className="card-header-icon"/><span className="card-title">core metrics</span>
                <span className="card-badge">titanic_cleaned.csv</span>
              </div>
              <div className="card-body">
                <div className="stats-grid">
                  <div className="stat-cell"><div className="stat-label">total rows</div><div className="stat-value">{statsData.totalRows !== '—' ? statsData.totalRows : 891}</div><div className="stat-unit">passengers</div></div>
                  <div className="stat-cell"><div className="stat-label">survived</div><div className="stat-value green">{statsData.survived !== '—' ? statsData.survived : 342}</div><div className="stat-unit">{statsData.survivalPct !== '—' ? statsData.survivalPct : '38.38%'}</div></div>
                  <div className="stat-cell"><div className="stat-label">avg age</div><div className="stat-value amber">{statsData.avgAge !== '—' ? statsData.avgAge : '29.7'}</div><div className="stat-unit">years</div></div>
                  <div className="stat-cell"><div className="stat-label">avg fare</div><div className="stat-value">{statsData.avgFare !== '—' ? statsData.avgFare : '32.2'}</div><div className="stat-unit">£ GBP</div></div>
                </div>
              </div>
            </div>
            <div className="card">
              <div className="card-header">
                <div className="card-header-icon amber"/><span className="card-title amber">column statistics</span>
                <span className="card-badge">describe()</span>
              </div>
              <div className="card-body" style={{ padding: 0 }}>
                <table className="data-table">
                  <thead><tr><th>COLUMN</th><th>MEAN</th><th>STD</th><th>MIN</th><th>MAX</th><th>NULL%</th></tr></thead>
                  <tbody>
                    {(statsData.columns.length > 0 ? statsData.columns : [
                      { col:'Age', mean:'29.70', std:'14.53', min:'0.42', max:'80.0', nullPct:'19.9%', warn:true },
                      { col:'Fare', mean:'32.20', std:'49.69', min:'0.00', max:'512.3', nullPct:'0.0%', warn:false },
                      { col:'Pclass', mean:'2.31', std:'0.84', min:'1.00', max:'3.0', nullPct:'0.0%', warn:false },
                      { col:'SibSp', mean:'0.52', std:'1.10', min:'0.00', max:'8.0', nullPct:'0.0%', warn:false },
                      { col:'Parch', mean:'0.38', std:'0.81', min:'0.00', max:'6.0', nullPct:'0.0%', warn:false },
                      { col:'Survived', mean:'0.38', std:'0.49', min:'0.00', max:'1.0', nullPct:'0.0%', warn:false },
                    ]).map(r => (
                      <tr key={r.col}>
                        <td className="highlight">{r.col}</td>
                        <td>{r.mean}</td><td>{r.std}</td><td>{r.min}</td><td>{r.max}</td>
                        <td className={r.warn ? 'warn' : ''}>{r.nullPct}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div className="card">
              <div className="card-header">
                <div className="card-header-icon green"/><span className="card-title green">survival rate by group</span>
                <span className="card-badge">group_by</span>
              </div>
              <div className="card-body">
                <div className="bar-chart">
                  {[
                    { label:'1st Class', pct:63, color:'green' },
                    { label:'2nd Class', pct:47, color:'amber' },
                    { label:'3rd Class', pct:24, color:'red' },
                    { label:'Female', pct:74, color:'cyan' },
                    { label:'Male', pct:19, color:'red' },
                  ].map(b => (
                    <div key={b.label} className="bar-row">
                      <div className="bar-label">{b.label}</div>
                      <div className="bar-track"><div className={`bar-fill ${b.color}`} style={{ width: `${b.pct}%` }} /></div>
                      <div className="bar-num" style={{ color: `var(--${b.color})` }}>{b.pct}%</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>{/* end stats panel */}

          {/* ── 可视化面板 ── */}
          <div className={`panel-content ${activeTab === 'charts' ? 'active' : ''}`} id="panel-charts">
            {chartImages.length > 0 ? (
              chartImages.map((img, i) => (
                <div className="card" key={i}>
                  <div className="card-header">
                    <div className={`card-header-icon ${COLOR_MAP[i % COLOR_MAP.length]}`}/>
                    <span className={`card-title ${COLOR_MAP[i % COLOR_MAP.length]}`}>{img.title}</span>
                    <span className="card-badge">{img.metadata?.column || img.metadata?.feature || ''}</span>
                  </div>
                  <div className="card-body" style={{ padding: '12px 8px' }}>
                    {img.type === 'heatmap' ? (
                      <HeatmapChart data={img.data} />
                    ) : img.type === 'native' ? (
                      <NativeChart type={img.metadata?.chart_type} data={img.data} meta={img.metadata} />
                    ) : (
                      <img src={img.src} alt={img.title} style={{ width: '100%', borderRadius: '4px', border: '1px solid var(--border)' }} />
                    )}
                  </div>
                </div>
              ))
            ) : (
              <div className="card">
                <div className="card-header">
                  <div className="card-header-icon"/><span className="card-title">survived distribution</span>
                  <span className="card-badge">plot_distribution()</span>
                </div>
                <div className="card-body">
                  <div className="chart-row">
                    <div className="donut-wrap">
                      <svg width="120" height="120" viewBox="0 0 120 120">
                        <circle className="ring-bg" cx="60" cy="60" r="46" strokeWidth="10"/>
                        <circle className="ring-fg" cx="60" cy="60" r="46" strokeWidth="10" stroke="var(--red)" strokeDasharray="289" strokeDashoffset="111" transform="rotate(-90 60 60)"/>
                        <circle className="ring-fg" cx="60" cy="60" r="46" strokeWidth="10" stroke="var(--green)" strokeDasharray="289" strokeDashoffset="222" transform="rotate(-90 60 60)" style={{ opacity: 0.6 }}/>
                        <text x="60" y="56" textAnchor="middle" fontFamily="Orbitron,monospace" fontSize="18" fontWeight="700" fill="var(--cyan)">38.4</text>
                        <text x="60" y="70" textAnchor="middle" fontFamily="Share Tech Mono,monospace" fontSize="10" fill="var(--text-muted)">% SURVIVED</text>
                      </svg>
                      <div className="donut-legend">
                        <div className="legend-item"><div className="legend-dot" style={{ background:'var(--green)' }}/>Survived: 342</div>
                        <div className="legend-item"><div className="legend-dot" style={{ background:'var(--red)' }}/>Not survived: 549</div>
                      </div>
                    </div>
                    <div style={{ display:'flex', flexDirection:'column', gap:'8px' }}>
                      <div style={{ fontFamily:'var(--font-mono)', fontSize:'10px', color:'var(--text-muted)', letterSpacing:'1px', marginBottom:'4px' }}>EMBARKATION PORT</div>
                      {[
                        { label:'S', pct:72, count:646, color:'cyan' },
                        { label:'C', pct:20, count:168, color:'amber' },
                        { label:'Q', pct:8, count:77, color:'red' },
                      ].map(b => (
                        <div key={b.label} className="bar-row">
                          <div className="bar-label" style={{ width:'30px' }}>{b.label}</div>
                          <div className="bar-track"><div className={`bar-fill ${b.color}`} style={{ width:`${b.pct}%` }}/></div>
                          <div className="bar-num">{b.count}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div style={{ textAlign:'center', color:'var(--text-muted)', fontSize:'11px', marginTop:'12px', fontFamily:'var(--font-mono)' }}>
                    静态预览 · 输入"画年龄分布图"获取真实图表
                  </div>
                </div>
              </div>
            )}
          </div>{/* end charts panel */}

          {/* ── 模型面板 ── */}
          <div className={`panel-content ${activeTab === 'model' ? 'active' : ''}`} id="panel-model">
            <div className="card">
              <div className="card-header">
                <div className="card-header-icon"/>
                <span className="card-title">{modelData.modelType !== '—' ? modelData.modelType : 'random forest'} classifier</span>
                <span className="card-badge">n_estimators=100</span>
              </div>
              <div className="card-body">
                {modelData.accuracy == null ? (
                  <div style={{ textAlign:'center', color:'var(--text-muted)', fontFamily:'var(--font-mono)', fontSize:'12px', padding:'20px 0' }}>
                    尚未训练模型<br/><span style={{ fontSize:'10px' }}>输入"训练随机森林模型"开始训练</span>
                  </div>
                ) : (
                  <div className="metric-ring-grid">
                    {[
                      { l:'accuracy', v:`${modelData.accuracy}%`, c:'cyan', offset: Math.round(163 * (1 - modelData.accuracy / 100)) },
                      { l:'f1 score', v:`${modelData.f1}%`, c:'green', offset: Math.round(163 * (1 - (modelData.f1 || 0) / 100)) },
                      { l:'roc-auc', v:modelData.auc ? `${modelData.auc}%` : 'N/A', c:'amber', offset: Math.round(163 * (1 - (modelData.auc || 0) / 100)) },
                    ].map((m, i) => (
                      <div key={i} className="metric-ring">
                        <svg width="64" height="64" className="ring-svg">
                          <circle className="ring-bg" cx="32" cy="32" r="26" strokeWidth="5"/>
                          <circle className="ring-fg" cx="32" cy="32" r="26" strokeWidth="5" stroke={`var(--${m.c})`} strokeDasharray="163" strokeDashoffset={m.offset}/>
                        </svg>
                        <div className={`metric-val ${m.c}`} style={{ marginTop:'-44px', position:'relative', zIndex:1, fontSize:'14px' }}>{m.v}</div>
                        <div style={{ marginTop:'28px' }}/>
                        <div className="metric-lbl">{m.l}</div>
                      </div>
                    ))}
                  </div>
                )}
                {modelData.cvMean != null && (
                  <div style={{ fontFamily:'var(--font-mono)', fontSize:'10px', color:'var(--text-muted)', marginTop:'8px', textAlign:'center' }}>
                    5折交叉验证：<span style={{ color:'var(--cyan)' }}>{(modelData.cvMean * 100).toFixed(1)}% ± {(modelData.cvStd * 100).toFixed(1)}%</span>
                  </div>
                )}
              </div>
            </div>
            <div className="card">
              <div className="card-header">
                <div className="card-header-icon amber"/><span className="card-title amber">confusion matrix</span>
                <span className="card-badge">test set · {(modelData.confusionMatrix[0]?.[0] || 0) + (modelData.confusionMatrix[0]?.[1] || 0) + (modelData.confusionMatrix[1]?.[0] || 0) + (modelData.confusionMatrix[1]?.[1] || 0)} samples</span>
              </div>
              <div className="card-body">
                <div style={{ display:'flex', gap:'20px', alignItems:'center' }}>
                  <div className="confusion-grid">
                    <div className="cm-header"/><div className="cm-header">Pred 0</div><div className="cm-header">Pred 1</div>
                    <div className="cm-header">Act 0</div>
                    <div className="cm-cell cm-tp">{modelData.confusionMatrix[0]?.[0] ?? 0}</div>
                    <div className="cm-cell cm-fp">{modelData.confusionMatrix[0]?.[1] ?? 0}</div>
                    <div className="cm-header">Act 1</div>
                    <div className="cm-cell cm-fn">{modelData.confusionMatrix[1]?.[0] ?? 0}</div>
                    <div className="cm-cell cm-tn">{modelData.confusionMatrix[1]?.[1] ?? 0}</div>
                  </div>
                  <div style={{ fontFamily:'var(--font-mono)', fontSize:'10px', display:'flex', flexDirection:'column', gap:'6px' }}>
                    <div style={{ color:'var(--green)' }}>TP: {modelData.confusionMatrix[0]?.[0] ?? 0} · TN: {modelData.confusionMatrix[1]?.[1] ?? 0}</div>
                    <div style={{ color:'var(--red)' }}>FP: {modelData.confusionMatrix[0]?.[1] ?? 0} · FN: {modelData.confusionMatrix[1]?.[0] ?? 0}</div>
                  </div>
                </div>
              </div>
            </div>
            <div className="card">
              <div className="card-header">
                <div className="card-header-icon green"/><span className="card-title green">feature importance</span>
                <span className="card-badge">gini impurity</span>
              </div>
              <div className="card-body">
                <div className="feat-list">
                  {(Array.isArray(modelData.featureImportance) && modelData.featureImportance.length > 0
                    ? modelData.featureImportance.slice(0, 6).map(f => ({ name: f.feature, pct: Math.round(f.importance * 100) }))
                    : [{ name:'Sex', pct:34 }, { name:'Fare', pct:26 }, { name:'Age', pct:19 }, { name:'Pclass', pct:13 }, { name:'SibSp', pct:5 }, { name:'Parch', pct:3 }]
                  ).map(f => (
                    <div key={f.name} className="feat-row">
                      <div className="feat-name">{f.name}</div>
                      <div className="feat-bar"><div className="feat-fill" style={{ width:`${Math.min(f.pct, 100)}%` }}/></div>
                      <div className="feat-pct">{f.pct}%</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>{/* end model panel */}

          {/* ── 底部 Ticker ── */}
          <div className="ticker-bar">
            <div className="ticker-inner">
              {[1, 2].map(k => (
                <React.Fragment key={k}>
                  <span className="ticker-seg">STATUS</span><span className="ticker-val">{isConnected ? 'CONNECTED' : 'OFFLINE'}</span>
                  <span className="ticker-seg">SESSION</span><span className="ticker-val">{sessionId ? sessionId.slice(0, 8) + '...' : 'NONE'}</span>
                  <span className="ticker-seg">ROWS</span><span className="ticker-val">891</span>
                  <span className="ticker-seg">SURVIVED</span><span className="ticker-val">342 (38.38%)</span>
                  <span className="ticker-seg">AVG_AGE</span><span className="ticker-val">29.70</span>
                  <span className="ticker-seg">AVG_FARE</span><span className="ticker-val">£32.20</span>
                  <span className="ticker-seg">MODEL</span><span className="ticker-val">{modelData.accuracy ? `RF ACC=${modelData.accuracy}%` : 'Not trained'}</span>
                  <span className="ticker-seg">CHARTS</span><span className="ticker-val">{chartImages.length} generated</span>
                </React.Fragment>
              ))}
            </div>
          </div>
        </div>{/* end left-side */}

        {/* ═══════════ 右侧聊天 ═══════════ */}
        <div className="right-side">
          <div className="chat-header">
            <div className="card-header-icon"/>
            <span className="chat-header-title">AI ANALYST · qwen-plus</span>
            <div className="agent-status">
              <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: isConnected ? 'var(--green)' : 'var(--red)', boxShadow: `0 0 6px ${isConnected ? 'var(--green)' : 'var(--red)'}`, animation: 'pulse-dot 2s ease-in-out infinite' }}/>
              {isChecking ? 'CONNECTING' : isConnected ? 'ONLINE' : 'OFFLINE'}
            </div>
          </div>

          <div className="messages">
            {messages.map(msg => {
              if (msg.role === 'typing') {
                return (
                  <div key={msg.id} className="msg">
                    <div className="msg-avatar ai">AI</div>
                    <div className="msg-body">
                      <div className="msg-meta">qwen-plus · 分析中...</div>
                      <div className="typing-indicator"><div className="typing-dot"/><div className="typing-dot"/><div className="typing-dot"/></div>
                    </div>
                  </div>
                );
              }
              return (
                <div key={msg.id} className={`msg ${msg.role === 'user' ? 'user' : ''}`}>
                  <div className={`msg-avatar ${msg.role === 'user' ? 'user' : 'ai'}`}>{msg.role === 'user' ? 'U' : 'AI'}</div>
                  <div className="msg-body">
                    <div className="msg-meta">{msg.role === 'user' ? msg.time : (msg.meta || `qwen-plus · ${msg.time}`)}</div>
                    <div className={`msg-bubble ${msg.role === 'user' ? 'user' : 'ai'}`} dangerouslySetInnerHTML={{ __html: msg.content }} />

                    {/* 热力图制品 → 「查看热力图」按钮，点击时替换面板中的热力图（不叠加）*/}
                    {msg.artifacts?.filter(a => a.type === 'heatmap_data').map((a, i) => (
                      <div key={`hm-${i}`} style={{ marginTop: '10px' }}>
                        <button
                          style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: 'linear-gradient(135deg, rgba(0,209,255,0.12), rgba(0,209,255,0.06))', border: '1px solid rgba(0,209,255,0.4)', borderRadius: '6px', padding: '7px 14px', color: 'var(--cyan)', fontFamily: 'var(--font-mono)', fontSize: '11px', cursor: 'pointer', letterSpacing: '0.5px', transition: 'all 0.2s' }}
                          onMouseEnter={e => { e.currentTarget.style.background = 'rgba(0,209,255,0.18)'; e.currentTarget.style.borderColor = 'var(--cyan)'; }}
                          onMouseLeave={e => { e.currentTarget.style.background = 'linear-gradient(135deg, rgba(0,209,255,0.12), rgba(0,209,255,0.06))'; e.currentTarget.style.borderColor = 'rgba(0,209,255,0.4)'; }}
                          onClick={() => {
                            const newChart = { type: 'heatmap', data: a.data, title: a.metadata?.title || a.data?.title || '特征相关性热力图', metadata: a.metadata || {} };
                            // 替换已有热力图，不叠加
                            setChartImages(prev => {
                              const filtered = prev.filter(c => c.type !== 'heatmap');
                              return [newChart, ...filtered].slice(0, 10);
                            });
                            setActiveTab('charts');
                          }}
                        >
                          <svg width="13" height="13" viewBox="0 0 13 13" fill="none">
                            <rect x="0" y="0" width="5.5" height="5.5" rx="1" fill="rgba(0,209,255,0.7)"/>
                            <rect x="7.5" y="0" width="5.5" height="5.5" rx="1" fill="rgba(255,45,85,0.7)"/>
                            <rect x="0" y="7.5" width="5.5" height="5.5" rx="1" fill="rgba(255,184,0,0.7)"/>
                            <rect x="7.5" y="7.5" width="5.5" height="5.5" rx="1" fill="rgba(0,255,157,0.5)"/>
                          </svg>
                          查看热力图
                        </button>
                      </div>
                    ))}

                    {/* 普通图片制品（直方图等 image 类型）→「📊 查看图表」按钮，点击时替换同列图表 */}
                    {msg.artifacts?.filter(a => a.type === 'image').map((a, i) => (
                      <div key={`img-${i}`} style={{ marginTop: '10px' }}>
                        <button
                          style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', background: 'linear-gradient(135deg, rgba(0,255,157,0.10), rgba(0,255,157,0.05))', border: '1px solid rgba(0,255,157,0.35)', borderRadius: '6px', padding: '7px 14px', color: 'var(--green)', fontFamily: 'var(--font-mono)', fontSize: '11px', cursor: 'pointer', letterSpacing: '0.5px', transition: 'all 0.2s' }}
                          onMouseEnter={e => { e.currentTarget.style.background = 'rgba(0,255,157,0.15)'; }}
                          onMouseLeave={e => { e.currentTarget.style.background = 'linear-gradient(135deg, rgba(0,255,157,0.10), rgba(0,255,157,0.05))'; }}
                          onClick={() => {
                            const newChart = { type: 'image', src: base64ToSrc(a.data), title: a.metadata?.title || a.metadata?.chart_type || '图表', metadata: a.metadata || {} };
                            setChartImages(prev => {
                              // 替换同标题同类型的旧图，防止重复
                              const filtered = prev.filter(p => !(p.type === 'image' && p.title === newChart.title));
                              return [newChart, ...filtered].slice(0, 10);
                            });
                            setActiveTab('charts');
                          }}
                        >
                          <svg width="13" height="13" viewBox="0 0 13 13" fill="none" stroke="var(--green)" strokeWidth="1.4">
                            <rect x="1" y="1" width="11" height="11" rx="1.5"/>
                            <path d="M1 9l3-3 2.5 2 3-4 2.5 3"/>
                          </svg>
                          查看图表
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
            <div ref={messagesEndRef} />
          </div>

          {/* 快捷提示词 */}
          <div className="quick-prompts">
            {['数据摘要统计', '画年龄分布图', '训练随机森林', '相关性热图', '各舱等级生存率图', '预测：35岁女性头等舱票价120'].map(p => (
              <button key={p} className="quick-btn" onClick={() => handleSendMessage(p)} disabled={isSending || !isConnected}>{p}</button>
            ))}
          </div>

          {/* 输入区域 */}
          <div className="chat-input-area">
            <div className="input-wrap">
              <textarea
                ref={textareaRef} className="chat-textarea" rows="1" value={inputValue}
                placeholder={!isConnected ? '⚠ 后端未连接，请先启动 FastAPI 服务...' : isSending ? '正在处理中，请稍候...' : '输入分析指令，例如：绘一张年龄分布直方图...'}
                disabled={isSending || !isConnected}
                onChange={e => { setInputValue(e.target.value); autoResize(e.target); }}
                onKeyDown={handleKey}
                style={{ opacity: (!isConnected || isSending) ? 0.5 : 1 }}
              />
              <button className="send-btn" onClick={() => handleSendMessage()} disabled={isSending || !isConnected || !inputValue.trim()} style={{ opacity: (isSending || !isConnected || !inputValue.trim()) ? 0.4 : 1 }}>
                {isSending ? (
                  <svg viewBox="0 0 16 16" fill="var(--cyan)" style={{ animation: 'spin 1s linear infinite' }}>
                    <circle cx="8" cy="8" r="6" fill="none" stroke="var(--cyan)" strokeWidth="1.5" strokeDasharray="20" strokeDashoffset="5"/>
                  </svg>
                ) : (
                  <svg viewBox="0 0 16 16" fill="none" stroke="var(--cyan)" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M2 8h12M9 3l5 5-5 5"/>
                  </svg>
                )}
              </button>
            </div>
            {sessionId && (
              <div style={{ fontSize: '9px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: '4px', paddingLeft: '4px' }}>
                SESSION: {sessionId}
              </div>
            )}
          </div>
        </div>{/* end right-side */}

      </main>

      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </>
  );
}
