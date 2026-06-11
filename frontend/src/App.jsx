
import { useState, useEffect, useRef, useCallback } from "react";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, Area, AreaChart, Cell, PieChart, Pie
} from "recharts";

// ═══════════════════════════════════════════════════════════════
// DESIGN TOKENS
// ═══════════════════════════════════════════════════════════════
const tokens = {
  bg: "#040d14",
  bgCard: "rgba(8,20,35,0.85)",
  bgGlass: "rgba(12,28,50,0.6)",
  border: "rgba(0,180,255,0.15)",
  borderBright: "rgba(0,200,255,0.4)",
  accentCyan: "#00d4ff",
  accentGold: "#f0a500",
  accentViolet: "#8b5cf6",
  accentGreen: "#00ff9d",
  accentRed: "#ff4757",
  textPrimary: "#e8f4fd",
  textSecondary: "#7ab3cc",
  textMuted: "#3d6478",
};

// ═══════════════════════════════════════════════════════════════
// MOCK DATA
// ═══════════════════════════════════════════════════════════════
const shapData = [
  { feature: "Carbonatite Occurrence", shap: 0.38, color: "#00d4ff" },
  { feature: "Thorium Anomaly Index", shap: 0.29, color: "#f0a500" },
  { feature: "Magnetic Anomaly", shap: 0.22, color: "#8b5cf6" },
  { feature: "Fault Distance (km)", shap: -0.17, color: "#ff4757" },
  { feature: "Clay / Weathering Index", shap: 0.15, color: "#00ff9d" },
  { feature: "Iron-Oxide Alteration", shap: 0.12, color: "#00d4ff" },
  { feature: "Circular Structure Score", shap: 0.10, color: "#f0a500" },
  { feature: "Rainfall (mm/yr)", shap: 0.08, color: "#8b5cf6" },
  { feature: "NDVI Index", shap: -0.06, color: "#ff4757" },
  { feature: "Elevation (m)", shap: 0.04, color: "#00ff9d" },
];

const radarData = [
  { subject: "Lithology", value: 88, fullMark: 100 },
  { subject: "Structure", value: 72, fullMark: 100 },
  { subject: "Geophysics", value: 65, fullMark: 100 },
  { subject: "Alteration", value: 80, fullMark: 100 },
  { subject: "Geochemistry", value: 55, fullMark: 100 },
  { subject: "Weathering", value: 45, fullMark: 100 },
];

const modelMetrics = [
  { name: "Accuracy", value: 91.4, icon: "⬡", color: "#00d4ff" },
  { name: "Precision", value: 88.7, icon: "◈", color: "#f0a500" },
  { name: "Recall", value: 85.3, icon: "⬟", color: "#8b5cf6" },
  { name: "F1 Score", value: 86.9, icon: "◇", color: "#00ff9d" },
  { name: "ROC-AUC", value: 94.2, icon: "⬠", color: "#00d4ff" },
  { name: "PR-AUC", value: 89.1, icon: "◆", color: "#f0a500" },
];

const rocData = Array.from({ length: 20 }, (_, i) => ({
  fpr: i / 19,
  tpr: Math.min(1, Math.pow(i / 19, 0.3) + Math.random() * 0.04),
  random: i / 19,
}));

const depositTypes = [
  { name: "Carbonatite", value: 38, color: "#00d4ff" },
  { name: "Ion-Adsorption Clay", value: 28, color: "#f0a500" },
  { name: "Alkaline Igneous", value: 19, color: "#8b5cf6" },
  { name: "Placer / HM Sand", value: 15, color: "#00ff9d" },
];

const featureTableData = [
  { param: "Rock Type", value: "Carbonatite / Alkaline", status: "High", score: 0.92 },
  { param: "Fault Distance", value: "1.8 km", status: "High", score: 0.84 },
  { param: "Mag. Anomaly", value: "+42 nT", status: "High", score: 0.79 },
  { param: "Th Concentration", value: "18.4 ppm", status: "High", score: 0.76 },
  { param: "Clay Index", value: "0.68", status: "Medium", score: 0.58 },
  { param: "Iron-Oxide Index", value: "0.54", status: "Medium", score: 0.51 },
  { param: "Rainfall", value: "1820 mm/yr", status: "Medium", score: 0.47 },
  { param: "NDVI", value: "0.41", status: "Low", score: 0.31 },
];

const workflowSteps = [
  {
    id: "01",
    title: "Multi-Source\nData Collection",
    icon: "🛰",
    desc: "Sentinel-2, Landsat 8/9, ASTER imagery + aeromagnetic surveys + DEM terrain data + geochemical field samples",
    color: "#00d4ff",
  },
  {
    id: "02",
    title: "Feature\nExtraction",
    icon: "⚙",
    desc: "NDVI, iron-oxide index, clay signature, lineament density, RMPI, CFS, HTPI, TAI composite indices",
    color: "#f0a500",
  },
  {
    id: "03",
    title: "ML\nPrediction",
    icon: "🧠",
    desc: "XGBoost / Random Forest trained on labeled REE occurrences with spatial cross-validation",
    color: "#8b5cf6",
  },
  {
    id: "04",
    title: "Explainability\n(XAI)",
    icon: "🔍",
    desc: "SHAP values, partial dependence plots, and feature importance to explain every prediction",
    color: "#00ff9d",
  },
  {
    id: "05",
    title: "GIS\nVisualization",
    icon: "🗺",
    desc: "Interactive prospectivity heatmaps, geological layers, fault networks, and anomaly overlays",
    color: "#00d4ff",
  },
];

const geologicalLayers = [
  { id: "carbonatite", label: "Carbonatite Outcrops", color: "#00d4ff", active: true },
  { id: "faults", label: "Fault Networks", color: "#ff4757", active: true },
  { id: "magnetic", label: "Magnetic Anomalies", color: "#f0a500", active: false },
  { id: "radiometric", label: "Radiometric (Th/U)", color: "#8b5cf6", active: false },
  { id: "heatmap", label: "Prospectivity Heatmap", color: "#00ff9d", active: true },
  { id: "alteration", label: "Alteration Zones", color: "#ff6b35", active: false },
];

// ═══════════════════════════════════════════════════════════════
// PARTICLE BACKGROUND
// ═══════════════════════════════════════════════════════════════
function ParticleCanvas() {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    const particles = Array.from({ length: 80 }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      r: Math.random() * 1.4 + 0.3,
      dx: (Math.random() - 0.5) * 0.3,
      dy: (Math.random() - 0.5) * 0.3,
      opacity: Math.random() * 0.5 + 0.1,
    }));
    let raf;
    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      particles.forEach((p) => {
        p.x += p.dx;
        p.y += p.dy;
        if (p.x < 0) p.x = canvas.width;
        if (p.x > canvas.width) p.x = 0;
        if (p.y < 0) p.y = canvas.height;
        if (p.y > canvas.height) p.y = 0;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(0,212,255,${p.opacity})`;
        ctx.fill();
      });
      // Draw connecting lines
      particles.forEach((a, i) => {
        particles.slice(i + 1).forEach((b) => {
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d < 100) {
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(0,180,255,${0.08 * (1 - d / 100)})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        });
      });
      raf = requestAnimationFrame(draw);
    }
    draw();
    return () => cancelAnimationFrame(raf);
  }, []);
  return (
    <canvas
      ref={canvasRef}
      style={{
        position: "absolute", inset: 0, width: "100%", height: "100%",
        pointerEvents: "none", zIndex: 0,
      }}
    />
  );
}

// ═══════════════════════════════════════════════════════════════
// GLOBE SVG COMPONENT
// ═══════════════════════════════════════════════════════════════
function GlobeIllustration() {
  return (
    <svg viewBox="0 0 400 400" style={{ width: "100%", maxWidth: 380, display: "block", margin: "0 auto" }}>
      <defs>
        <radialGradient id="globeGrad" cx="38%" cy="35%">
          <stop offset="0%" stopColor="#0a3a5c" />
          <stop offset="60%" stopColor="#041828" />
          <stop offset="100%" stopColor="#010810" />
        </radialGradient>
        <radialGradient id="glowGrad" cx="50%" cy="50%">
          <stop offset="0%" stopColor="#00d4ff" stopOpacity="0.15" />
          <stop offset="100%" stopColor="#00d4ff" stopOpacity="0" />
        </radialGradient>
        <filter id="glow">
          <feGaussianBlur stdDeviation="3" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
        <clipPath id="globeClip">
          <circle cx="200" cy="200" r="155" />
        </clipPath>
      </defs>
      {/* Outer glow */}
      <circle cx="200" cy="200" r="185" fill="url(#glowGrad)" />
      {/* Globe body */}
      <circle cx="200" cy="200" r="155" fill="url(#globeGrad)" />
      {/* Grid lines */}
      {[-60, -30, 0, 30, 60].map((lat, i) => {
        const y = 200 + (lat / 90) * 140;
        const w = Math.sqrt(Math.max(0, 155 ** 2 - (y - 200) ** 2));
        return w > 5 ? (
          <ellipse key={i} cx="200" cy={y} rx={w} ry={w * 0.18}
            fill="none" stroke="rgba(0,180,255,0.18)" strokeWidth="0.7" clipPath="url(#globeClip)" />
        ) : null;
      })}
      {[-120, -90, -60, -30, 0, 30, 60, 90, 120, 150].map((lng, i) => (
        <ellipse key={i} cx="200" cy="200" rx={Math.abs(Math.cos((lng * Math.PI) / 180)) * 155} ry="155"
          transform={`rotate(${lng},200,200)`}
          fill="none" stroke="rgba(0,180,255,0.12)" strokeWidth="0.7" clipPath="url(#globeClip)" />
      ))}
      {/* Landmass shapes (stylized) */}
      <g clipPath="url(#globeClip)" fill="rgba(0,80,130,0.55)" stroke="rgba(0,200,255,0.25)" strokeWidth="0.5">
        <path d="M120,130 Q145,110 175,120 Q200,115 210,135 Q220,155 200,170 Q180,185 155,175 Q130,165 120,145 Z" />
        <path d="M220,145 Q250,135 270,150 Q285,165 275,185 Q260,200 240,195 Q220,185 215,165 Z" />
        <path d="M155,200 Q175,195 190,210 Q195,230 175,240 Q155,245 145,225 Q140,210 155,200 Z" />
        <path d="M240,215 Q265,205 280,220 Q290,238 270,250 Q250,258 238,242 Z" />
        <path d="M110,165 Q130,160 140,175 Q145,192 125,198 Q105,200 100,182 Z" />
      </g>
      {/* Hotspot markers */}
      {[
        { x: 175, y: 140, r: 4 }, { x: 255, y: 162, r: 3.5 },
        { x: 168, y: 218, r: 3 }, { x: 258, y: 232, r: 3 },
        { x: 120, y: 180, r: 2.5 },
      ].map((dot, i) => (
        <g key={i} filter="url(#glow)">
          <circle cx={dot.x} cy={dot.y} r={dot.r + 4} fill="rgba(0,212,255,0.1)" />
          <circle cx={dot.x} cy={dot.y} r={dot.r} fill="#00d4ff" opacity="0.9" />
        </g>
      ))}
      {/* Orbit ring */}
      <ellipse cx="200" cy="200" rx="175" ry="50" fill="none"
        stroke="rgba(0,212,255,0.25)" strokeWidth="1" strokeDasharray="4 6" />
      {/* Satellite dot on orbit */}
      <circle cx="375" cy="200" r="5" fill="#f0a500" filter="url(#glow)" />
      {/* Globe border glow */}
      <circle cx="200" cy="200" r="155" fill="none" stroke="rgba(0,200,255,0.4)" strokeWidth="1.5" />
      {/* Highlight */}
      <ellipse cx="165" cy="155" rx="40" ry="28" fill="rgba(255,255,255,0.04)" transform="rotate(-20,165,155)" />
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════
// PROSPECTIVITY GAUGE
// ═══════════════════════════════════════════════════════════════
function ProspectivityGauge({ score = 78 }) {
  const r = 90, cx = 120, cy = 125;
  const startAngle = -200, endAngle = 20;
  const totalArc = endAngle - startAngle;
  const fillArc = (score / 100) * totalArc;
  function polarToXY(deg, radius) {
    const rad = (deg * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  }
  function describeArc(startDeg, endDeg, r) {
    const s = polarToXY(startDeg, r), e = polarToXY(endDeg, r);
    const large = endDeg - startDeg > 180 ? 1 : 0;
    return `M ${s.x} ${s.y} A ${r} ${r} 0 ${large} 1 ${e.x} ${e.y}`;
  }
  const needle = polarToXY(startAngle + fillArc, 72);
  const cat = score >= 70 ? { label: "HIGH POTENTIAL", color: "#00ff9d" }
    : score >= 40 ? { label: "MEDIUM POTENTIAL", color: "#f0a500" }
    : { label: "LOW POTENTIAL", color: "#ff4757" };
  return (
    <svg viewBox="0 0 240 170" style={{ width: "100%", maxWidth: 280 }}>
      <defs>
        <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#ff4757" />
          <stop offset="50%" stopColor="#f0a500" />
          <stop offset="100%" stopColor="#00ff9d" />
        </linearGradient>
        <filter id="needleGlow">
          <feGaussianBlur stdDeviation="2" result="b" />
          <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      {/* Background track */}
      <path d={describeArc(startAngle, endAngle, r)} fill="none" stroke="rgba(0,180,255,0.12)" strokeWidth="14" strokeLinecap="round" />
      {/* Gradient fill */}
      <path d={describeArc(startAngle, startAngle + fillArc, r)} fill="none"
        stroke="url(#gaugeGrad)" strokeWidth="14" strokeLinecap="round" />
      {/* Center circle */}
      <circle cx={cx} cy={cy} r="28" fill="rgba(4,13,20,0.95)" stroke="rgba(0,200,255,0.25)" strokeWidth="1" />
      {/* Score text */}
      <text x={cx} y={cy + 2} textAnchor="middle" dominantBaseline="middle"
        style={{ fontSize: 22, fontWeight: 700, fill: "#e8f4fd", fontFamily: "monospace" }}>
        {score}
      </text>
      <text x={cx} y={cy + 20} textAnchor="middle"
        style={{ fontSize: 8, fill: "#7ab3cc", fontFamily: "monospace", letterSpacing: 1 }}>
        / 100
      </text>
      {/* Needle */}
      <line x1={cx} y1={cy} x2={needle.x} y2={needle.y}
        stroke="#fff" strokeWidth="2.5" strokeLinecap="round" filter="url(#needleGlow)" />
      <circle cx={cx} cy={cy} r="5" fill="#00d4ff" />
      {/* Label */}
      <text x={cx} y={cy + 50} textAnchor="middle"
        style={{ fontSize: 9, fontWeight: 700, fill: cat.color, fontFamily: "monospace", letterSpacing: 2 }}>
        {cat.label}
      </text>
      {/* Min/Max ticks */}
      <text x={polarToXY(startAngle, r + 14).x - 6} y={polarToXY(startAngle, r + 14).y + 4}
        style={{ fontSize: 8, fill: "#3d6478", fontFamily: "monospace" }}>0</text>
      <text x={polarToXY(endAngle, r + 14).x - 10} y={polarToXY(endAngle, r + 14).y + 4}
        style={{ fontSize: 8, fill: "#3d6478", fontFamily: "monospace" }}>100</text>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════
// MOCK GIS MAP
// ═══════════════════════════════════════════════════════════════
function MockGISMap({ layers }) {
  const activeIds = layers.filter(l => l.active).map(l => l.id);
  return (
    <svg viewBox="0 0 700 420" style={{ width: "100%", borderRadius: 8, display: "block" }}>
      <defs>
        <radialGradient id="heat1" cx="50%" cy="50%">
          <stop offset="0%" stopColor="#00ff9d" stopOpacity="0.55" />
          <stop offset="100%" stopColor="#00ff9d" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="heat2" cx="50%" cy="50%">
          <stop offset="0%" stopColor="#f0a500" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#f0a500" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="heat3" cx="50%" cy="50%">
          <stop offset="0%" stopColor="#00d4ff" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#00d4ff" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="mag1" cx="50%" cy="50%">
          <stop offset="0%" stopColor="#f0a500" stopOpacity="0.4" />
          <stop offset="100%" stopColor="transparent" />
        </radialGradient>
        <filter id="mapGlow">
          <feGaussianBlur stdDeviation="4" result="b" />
          <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      {/* Background terrain */}
      <rect width="700" height="420" fill="#040d14" rx="8" />
      {/* Terrain contours */}
      {[
        "M0,200 Q100,180 200,195 Q300,210 400,190 Q500,170 600,185 Q650,192 700,180",
        "M0,240 Q80,225 180,235 Q280,245 380,230 Q480,215 580,228 Q640,235 700,220",
        "M0,160 Q120,145 220,158 Q320,172 420,155 Q520,138 620,150 Q660,156 700,145",
        "M0,280 Q90,268 190,275 Q290,282 390,268 Q490,254 590,265 Q645,272 700,260",
      ].map((d, i) => (
        <path key={i} d={d} fill="none" stroke="rgba(0,100,140,0.18)" strokeWidth="1" />
      ))}
      {/* Geological patches */}
      <path d="M80,100 Q130,85 175,95 Q195,105 190,130 Q185,155 155,160 Q120,162 100,145 Q75,128 80,100 Z"
        fill="rgba(0,60,100,0.4)" stroke="rgba(0,180,255,0.2)" strokeWidth="0.8" />
      <path d="M280,60 Q340,45 390,65 Q415,80 405,110 Q390,135 355,140 Q315,142 295,120 Q270,98 280,60 Z"
        fill="rgba(0,55,90,0.35)" stroke="rgba(0,180,255,0.15)" strokeWidth="0.8" />
      <path d="M500,130 Q555,115 595,130 Q615,145 605,175 Q590,200 555,205 Q515,207 498,185 Q480,162 500,130 Z"
        fill="rgba(0,50,85,0.3)" stroke="rgba(0,180,255,0.15)" strokeWidth="0.8" />
      <path d="M150,280 Q210,265 260,280 Q280,295 265,325 Q245,350 210,355 Q170,355 153,330 Q138,305 150,280 Z"
        fill="rgba(0,55,90,0.3)" stroke="rgba(0,180,255,0.12)" strokeWidth="0.8" />
      <path d="M420,250 Q480,235 530,255 Q548,270 538,300 Q522,325 490,330 Q455,332 438,308 Q420,282 420,250 Z"
        fill="rgba(0,50,85,0.28)" stroke="rgba(0,180,255,0.12)" strokeWidth="0.8" />

      {/* Heatmap blobs */}
      {activeIds.includes("heatmap") && (
        <g opacity="0.85">
          <ellipse cx="155" cy="125" rx="80" ry="65" fill="url(#heat1)" />
          <ellipse cx="340" cy="95" rx="70" ry="58" fill="url(#heat2)" />
          <ellipse cx="550" cy="160" rx="65" ry="55" fill="url(#heat3)" />
          <ellipse cx="210" cy="310" rx="55" ry="45" fill="url(#heat2)" />
          <ellipse cx="478" cy="285" rx="60" ry="50" fill="url(#heat1)" />
        </g>
      )}

      {/* Magnetic anomaly halos */}
      {activeIds.includes("magnetic") && (
        <g opacity="0.6">
          <ellipse cx="155" cy="125" rx="110" ry="90" fill="url(#mag1)" />
          <ellipse cx="550" cy="160" rx="95" ry="80" fill="url(#mag1)" />
        </g>
      )}

      {/* Fault lines */}
      {activeIds.includes("faults") && (
        <g stroke="#ff4757" strokeWidth="1.5" strokeDasharray="6 3" opacity="0.7">
          <line x1="50" y1="50" x2="320" y2="380" />
          <line x1="200" y1="30" x2="450" y2="410" />
          <line x1="380" y1="20" x2="680" y2="350" />
          <line x1="10" y1="200" x2="700" y2="180" />
          <line x1="100" y1="390" x2="600" y2="80" />
        </g>
      )}

      {/* Carbonatite outcrops */}
      {activeIds.includes("carbonatite") && (
        <g filter="url(#mapGlow)">
          {[
            { x: 155, y: 125 }, { x: 340, y: 95 }, { x: 550, y: 165 },
            { x: 210, y: 310 }, { x: 478, y: 285 }, { x: 90, y: 270 },
            { x: 610, y: 310 },
          ].map((p, i) => (
            <g key={i}>
              <circle cx={p.x} cy={p.y} r="12" fill="rgba(0,212,255,0.12)" stroke="#00d4ff" strokeWidth="1" />
              <circle cx={p.x} cy={p.y} r="5" fill="#00d4ff" opacity="0.9" />
            </g>
          ))}
        </g>
      )}

      {/* Radiometric */}
      {activeIds.includes("radiometric") && (
        <g opacity="0.55">
          {[
            { x: 155, y: 125, r: 35 }, { x: 340, y: 95, r: 28 }, { x: 550, y: 165, r: 30 },
          ].map((p, i) => (
            <circle key={i} cx={p.x} cy={p.y} r={p.r}
              fill="rgba(139,92,246,0.3)" stroke="rgba(139,92,246,0.5)" strokeWidth="1" strokeDasharray="3 2" />
          ))}
        </g>
      )}

      {/* Alteration zones */}
      {activeIds.includes("alteration") && (
        <g opacity="0.5">
          {[
            { x: 155, y: 125 }, { x: 478, y: 285 },
          ].map((p, i) => (
            <ellipse key={i} cx={p.x} cy={p.y} rx={45} ry={32}
              fill="rgba(255,107,53,0.2)" stroke="rgba(255,107,53,0.5)" strokeWidth="1" strokeDasharray="4 2" />
          ))}
        </g>
      )}

      {/* Coordinate overlay */}
      <g opacity="0.3">
        {[0, 1, 2, 3].map(i => (
          <line key={i} x1={175 * i} y1="0" x2={175 * i} y2="420" stroke="#00d4ff" strokeWidth="0.4" />
        ))}
        {[0, 1, 2, 3, 4].map(i => (
          <line key={i} x1="0" y1={105 * i} x2="700" y2={105 * i} stroke="#00d4ff" strokeWidth="0.4" />
        ))}
      </g>

      {/* Compass */}
      <g transform="translate(655,35)">
        <circle r="18" fill="rgba(4,13,20,0.9)" stroke="rgba(0,200,255,0.3)" strokeWidth="1" />
        <text textAnchor="middle" y="-6" style={{ fontSize: 9, fill: "#ff4757", fontFamily: "monospace", fontWeight: 700 }}>N</text>
        <text textAnchor="middle" y="14" style={{ fontSize: 7, fill: "#7ab3cc", fontFamily: "monospace" }}>S</text>
        <text x="9" y="3" style={{ fontSize: 7, fill: "#7ab3cc", fontFamily: "monospace" }}>E</text>
        <text x="-15" y="3" style={{ fontSize: 7, fill: "#7ab3cc", fontFamily: "monospace" }}>W</text>
        <line y1="-14" y2="-4" stroke="#ff4757" strokeWidth="1.5" />
        <line y1="4" y2="14" stroke="#7ab3cc" strokeWidth="1.5" />
      </g>

      {/* Scale bar */}
      <g transform="translate(30,398)">
        <line x1="0" y1="0" x2="80" y2="0" stroke="#7ab3cc" strokeWidth="1.5" />
        <line x1="0" y1="-4" x2="0" y2="4" stroke="#7ab3cc" strokeWidth="1.5" />
        <line x1="80" y1="-4" x2="80" y2="4" stroke="#7ab3cc" strokeWidth="1.5" />
        <text x="40" y="-6" textAnchor="middle" style={{ fontSize: 8, fill: "#7ab3cc", fontFamily: "monospace" }}>50 km</text>
      </g>
    </svg>
  );
}

// ═══════════════════════════════════════════════════════════════
// SHARED COMPONENTS
// ═══════════════════════════════════════════════════════════════
function SectionLabel({ children }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
      <div style={{ width: 3, height: 18, background: tokens.accentCyan, borderRadius: 2 }} />
      <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: 3, color: tokens.accentCyan, fontFamily: "monospace", textTransform: "uppercase" }}>
        {children}
      </span>
    </div>
  );
}

function GlassCard({ children, style = {}, glow = false }) {
  return (
    <div style={{
      background: tokens.bgGlass,
      border: `1px solid ${glow ? tokens.borderBright : tokens.border}`,
      borderRadius: 12,
      backdropFilter: "blur(12px)",
      boxShadow: glow ? `0 0 24px rgba(0,212,255,0.08), 0 4px 24px rgba(0,0,0,0.4)` : `0 4px 24px rgba(0,0,0,0.35)`,
      ...style,
    }}>
      {children}
    </div>
  );
}

function MetricCard({ name, value, icon, color }) {
  return (
    <GlassCard style={{ padding: "20px 24px", textAlign: "center" }}>
      <div style={{ fontSize: 22, marginBottom: 6 }}>{icon}</div>
      <div style={{ fontSize: 28, fontWeight: 800, color, fontFamily: "monospace", marginBottom: 4 }}>
        {value.toFixed(1)}%
      </div>
      <div style={{ fontSize: 11, color: tokens.textSecondary, letterSpacing: 2, fontFamily: "monospace", textTransform: "uppercase" }}>
        {name}
      </div>
      <div style={{ marginTop: 10, height: 3, borderRadius: 2, background: "rgba(255,255,255,0.05)" }}>
        <div style={{ height: "100%", width: `${value}%`, background: color, borderRadius: 2, transition: "width 1s ease" }} />
      </div>
    </GlassCard>
  );
}

function NavBar({ activeSection, setActiveSection }) {
  const navItems = ["Home", "Features", "Workflow", "Dashboard", "Results", "GIS Map", "Metrics"];
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    window.addEventListener("scroll", onScroll);
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  return (
    <nav style={{
      position: "fixed", top: 0, left: 0, right: 0, zIndex: 1000,
      background: scrolled ? "rgba(4,13,20,0.97)" : "rgba(4,13,20,0.7)",
      backdropFilter: "blur(20px)",
      borderBottom: `1px solid ${tokens.border}`,
      transition: "background 0.3s",
    }}>
      <div style={{ maxWidth: 1280, margin: "0 auto", padding: "0 32px", display: "flex", alignItems: "center", justifyContent: "space-between", height: 60 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 28, height: 28, borderRadius: 6, background: "linear-gradient(135deg,#00d4ff,#0066aa)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13 }}>⬡</div>
          <span style={{ fontWeight: 800, fontSize: 16, color: tokens.textPrimary, fontFamily: "monospace", letterSpacing: 1 }}>
            GeoREE <span style={{ color: tokens.accentCyan }}>AI</span>
          </span>
        </div>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {navItems.map(item => (
            <button key={item} onClick={() => setActiveSection(item)}
              style={{
                background: activeSection === item ? "rgba(0,212,255,0.12)" : "transparent",
                border: activeSection === item ? `1px solid rgba(0,212,255,0.3)` : "1px solid transparent",
                color: activeSection === item ? tokens.accentCyan : tokens.textSecondary,
                padding: "5px 12px", borderRadius: 6, cursor: "pointer",
                fontSize: 12, fontFamily: "monospace", letterSpacing: 0.5,
                transition: "all 0.2s",
              }}>
              {item}
            </button>
          ))}
        </div>
      </div>
    </nav>
  );
}

// ═══════════════════════════════════════════════════════════════
// SECTIONS
// ═══════════════════════════════════════════════════════════════

function HeroSection({ setActiveSection }) {
  const stats = [
    { val: "94.2%", label: "ROC-AUC Score" },
    { val: "17+", label: "Geological Features" },
    { val: "3", label: "Deposit Model Types" },
    { val: "XAI", label: "Explainable Predictions" },
  ];
  return (
    <section style={{ minHeight: "100vh", display: "flex", alignItems: "center", position: "relative", overflow: "hidden", padding: "80px 32px 60px" }}>
      <ParticleCanvas />
      <div style={{
        position: "absolute", inset: 0, zIndex: 0,
        background: "radial-gradient(ellipse at 70% 40%, rgba(0,80,140,0.18) 0%, transparent 60%), radial-gradient(ellipse at 20% 80%, rgba(139,92,246,0.08) 0%, transparent 50%)",
      }} />
      <div style={{ maxWidth: 1280, margin: "0 auto", width: "100%", position: "relative", zIndex: 1, display: "flex", alignItems: "center", gap: 60, flexWrap: "wrap" }}>
        {/* Left: text */}
        <div style={{ flex: "1 1 420px" }}>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 8, background: "rgba(0,212,255,0.08)",
            border: "1px solid rgba(0,212,255,0.25)", borderRadius: 20, padding: "5px 14px", marginBottom: 28,
          }}>
            <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#00ff9d", display: "inline-block", boxShadow: "0 0 6px #00ff9d" }} />
            <span style={{ fontSize: 11, fontFamily: "monospace", color: tokens.textSecondary, letterSpacing: 2 }}>
              ML-DRIVEN MINERAL INTELLIGENCE
            </span>
          </div>
          <h1 style={{
            fontSize: "clamp(30px,4.5vw,56px)", fontWeight: 900, lineHeight: 1.12,
            color: tokens.textPrimary, marginBottom: 24, fontFamily: "monospace",
          }}>
            AI-Powered<br />
            <span style={{ color: tokens.accentCyan }}>Rare Earth Element</span><br />
            Prospectivity Mapping
          </h1>
          <p style={{ fontSize: 16, color: tokens.textSecondary, lineHeight: 1.7, marginBottom: 36, maxWidth: 520 }}>
            Integrating satellite remote sensing, geophysical surveys, and geochemical analysis with explainable machine learning to pinpoint REE mineralization — from carbonatites to ion-adsorption clays.
          </p>
          <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
            <button onClick={() => setActiveSection("GIS Map")}
              style={{
                background: "linear-gradient(135deg,#00d4ff,#0066aa)", color: "#04080d",
                border: "none", borderRadius: 8, padding: "12px 28px",
                fontWeight: 700, fontSize: 14, fontFamily: "monospace", cursor: "pointer",
                letterSpacing: 1, boxShadow: "0 0 20px rgba(0,212,255,0.3)",
              }}>
              ⬡ Explore GIS Map
            </button>
            <button onClick={() => setActiveSection("Dashboard")}
              style={{
                background: "transparent", color: tokens.textPrimary,
                border: `1px solid ${tokens.borderBright}`, borderRadius: 8, padding: "12px 28px",
                fontWeight: 600, fontSize: 14, fontFamily: "monospace", cursor: "pointer",
                letterSpacing: 1,
              }}>
              ◈ Run Prediction
            </button>
          </div>
          {/* Stats row */}
          <div style={{ display: "flex", gap: 32, marginTop: 48, flexWrap: "wrap" }}>
            {stats.map(s => (
              <div key={s.label}>
                <div style={{ fontSize: 22, fontWeight: 800, color: tokens.accentCyan, fontFamily: "monospace" }}>{s.val}</div>
                <div style={{ fontSize: 11, color: tokens.textMuted, letterSpacing: 1, fontFamily: "monospace" }}>{s.label}</div>
              </div>
            ))}
          </div>
        </div>
        {/* Right: globe */}
        <div style={{ flex: "1 1 340px", display: "flex", justifyContent: "center" }}>
          <GlobeIllustration />
        </div>
      </div>
    </section>
  );
}

function FeaturesSection() {
  const features = [
    {
      icon: "🛰",
      title: "Remote Sensing Analysis",
      subtitle: "Sentinel-2 · Landsat · ASTER",
      desc: "Derive NDVI, iron-oxide indices, clay mineral signatures, and hydroxyl alteration maps from multi-spectral imagery. Identify structural lineaments and drainage anomalies at regional scale.",
      tags: ["Band Ratios", "PCA", "Alteration Indices"],
      color: tokens.accentCyan,
    },
    {
      icon: "📡",
      title: "Geophysical Analysis",
      subtitle: "Magnetics · Radiometrics",
      desc: "Detect buried carbonatite intrusions with aeromagnetic inversion. Map Th/U/K radiometric anomalies that fingerprint REE-favorable alteration halos and ring complex geometries.",
      tags: ["Aeromagnetics", "Gamma-Ray", "Th/U Ratio"],
      color: tokens.accentGold,
    },
    {
      icon: "⛏",
      title: "Geological Intelligence",
      subtitle: "Lithology · Structure · Geochemistry",
      desc: "Encode carbonatite occurrence, fault proximity, circular structure scores, and ICP-MS pathfinder chemistry (Th, Nb, Y, Zr) into structured feature vectors for deposit-type classification.",
      tags: ["Carbonatite", "Fault Density", "ICP-MS"],
      color: tokens.accentViolet,
    },
    {
      icon: "🔍",
      title: "Explainable AI (XAI)",
      subtitle: "SHAP · Feature Importance",
      desc: "Every prediction is paired with SHAP attribution plots, partial dependence profiles, and plain-language explanations — ensuring exploration decisions are audit-ready and scientifically defensible.",
      tags: ["SHAP Values", "LIME", "PDPs"],
      color: tokens.accentGreen,
    },
  ];
  return (
    <section style={{ padding: "80px 32px", maxWidth: 1280, margin: "0 auto" }}>
      <div style={{ textAlign: "center", marginBottom: 56 }}>
        <SectionLabel>Platform Capabilities</SectionLabel>
        <h2 style={{ fontSize: "clamp(26px,3.5vw,42px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace" }}>
          Four Pillars of REE Intelligence
        </h2>
        <p style={{ fontSize: 15, color: tokens.textSecondary, marginTop: 14, maxWidth: 580, margin: "14px auto 0" }}>
          No single sensor captures the full REE mineral system. GeoREE AI fuses every evidence stream into one coherent prediction.
        </p>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(280px,1fr))", gap: 24 }}>
        {features.map(f => (
          <GlassCard key={f.title} style={{ padding: 28 }}>
            <div style={{ fontSize: 36, marginBottom: 16 }}>{f.icon}</div>
            <h3 style={{ fontSize: 18, fontWeight: 700, color: f.color, fontFamily: "monospace", marginBottom: 4 }}>{f.title}</h3>
            <div style={{ fontSize: 11, color: tokens.textMuted, letterSpacing: 2, fontFamily: "monospace", marginBottom: 14 }}>{f.subtitle}</div>
            <p style={{ fontSize: 14, color: tokens.textSecondary, lineHeight: 1.65, marginBottom: 18 }}>{f.desc}</p>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {f.tags.map(t => (
                <span key={t} style={{
                  fontSize: 10, fontFamily: "monospace", fontWeight: 600,
                  color: f.color, background: `${f.color}15`,
                  border: `1px solid ${f.color}30`, borderRadius: 4, padding: "3px 8px",
                }}>{t}</span>
              ))}
            </div>
          </GlassCard>
        ))}
      </div>
    </section>
  );
}

function WorkflowSection() {
  return (
    <section style={{ padding: "80px 32px", background: "rgba(0,30,55,0.18)" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <div style={{ textAlign: "center", marginBottom: 56 }}>
          <SectionLabel>Exploration Pipeline</SectionLabel>
          <h2 style={{ fontSize: "clamp(26px,3.5vw,42px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace" }}>
            End-to-End Workflow
          </h2>
        </div>
        <div style={{ display: "flex", gap: 0, alignItems: "stretch", flexWrap: "wrap", justifyContent: "center" }}>
          {workflowSteps.map((step, i) => (
            <div key={step.id} style={{ display: "flex", alignItems: "stretch", flex: "1 1 180px", minWidth: 160 }}>
              <GlassCard style={{ padding: "28px 20px", textAlign: "center", flex: 1, position: "relative" }}>
                <div style={{
                  width: 40, height: 40, borderRadius: "50%", margin: "0 auto 16px",
                  background: `${step.color}18`, border: `2px solid ${step.color}40`,
                  display: "flex", alignItems: "center", justifyContent: "center", fontSize: 20,
                }}>
                  {step.icon}
                </div>
                <div style={{ fontSize: 10, color: step.color, fontFamily: "monospace", fontWeight: 700, letterSpacing: 2, marginBottom: 8 }}>
                  STEP {step.id}
                </div>
                <h4 style={{ fontSize: 13, fontWeight: 700, color: tokens.textPrimary, fontFamily: "monospace", whiteSpace: "pre-line", marginBottom: 10 }}>
                  {step.title}
                </h4>
                <p style={{ fontSize: 12, color: tokens.textSecondary, lineHeight: 1.6 }}>{step.desc}</p>
              </GlassCard>
              {i < workflowSteps.length - 1 && (
                <div style={{ display: "flex", alignItems: "center", padding: "0 4px", color: tokens.borderBright, fontSize: 18, flexShrink: 0 }}>→</div>
              )}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

// ═══════════════════════════════════════════════════════════════
// REAL API PREDICTION DASHBOARD
// ═══════════════════════════════════════════════════════════════
import { predictLocation, batchPredict, getBatchTemplateUrl } from "./api/predict.js";

const ROCK_TYPES = ["carbonatite","alkaline_igneous","peralkaline","pegmatite_nyf","pegmatite_lct","granite","syenite","basalt","metamorphic","sedimentary","alluvial","coastal_sand","weathered_regolith","other"];
const TECTONIC = ["rift","craton_margin","shield","arc","hotspot","stable_platform","passive_margin","unknown"];
const SOILS = ["clay_rich","lateritic","sandy","alluvial","loamy","rocky","black_soil","unknown"];
const CLIMATES = ["tropical","subtropical","temperate","arid","semi_arid","cold","unknown"];
const DRAINAGES = ["radial","circular","disrupted","dendritic","parallel","trellis","unknown"];

const DEFAULT_FORM = {
  rock_type: "carbonatite", tectonic_setting: "rift", soil_type: "lateritic",
  climate_class: "tropical", drainage_pattern: "circular",
  elevation_m: 220, slope_deg: 7, terrain_roughness: 0.55,
  fault_distance_km: 1.5, fault_density: 5.2, lineament_density: 0.88,
  circularity_index: 0.92, radial_drainage_score: 0.86,
  magnetic_anomaly: 92, radiometric_anomaly: 88,
  th_ppm: 75, u_ppm: 18, k_pct: 5.5,
  rainfall_mm: 1900, temperature_c: 27, weathering_intensity: 0.74,
  distance_to_coast_km: 85,
  iron_oxide_index: 0.81, silica_clay_index: 0.76,
  clay_rich_score: 0.82, heavy_mineral_sand_score: 0.30,
};

function FieldInput({ label, name, value, onChange, type = "number", step = 0.01, min, max }) {
  const inputStyle = {
    width: "100%", background: "rgba(0,20,40,0.7)", border: `1px solid ${tokens.border}`,
    borderRadius: 6, padding: "8px 12px", color: tokens.textPrimary,
    fontFamily: "monospace", fontSize: 13, outline: "none", boxSizing: "border-box",
  };
  return (
    <div>
      <label style={{ fontSize: 10, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 1.5, display: "block", marginBottom: 4 }}>
        {label.toUpperCase()}
      </label>
      {type === "select" ? (
        <select value={value} onChange={e => onChange(name, e.target.value)} style={{ ...inputStyle, cursor: "pointer" }}>
          {(min || []).map(opt => (
            <option key={opt} value={opt} style={{ background: "#040d14" }}>
              {opt.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase())}
            </option>
          ))}
        </select>
      ) : (
        <input type="number" value={value} step={step} min={min} max={max}
          onChange={e => onChange(name, parseFloat(e.target.value) || 0)}
          style={inputStyle} />
      )}
    </div>
  );
}

function FormGroup({ title, color, children }) {
  return (
    <GlassCard style={{ padding: 24 }}>
      <div style={{ fontSize: 11, color, fontFamily: "monospace", letterSpacing: 2.5, fontWeight: 700, marginBottom: 16, borderBottom: `1px solid ${color}22`, paddingBottom: 10 }}>
        {title}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        {children}
      </div>
    </GlassCard>
  );
}

function PredictionDashboard({ onPredict }) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [batchFile, setBatchFile] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchResult, setBatchResult] = useState(null);
  const [batchError, setBatchError] = useState(null);

  const setField = (name, val) => setForm(prev => ({ ...prev, [name]: val }));

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await predictLocation(form);
      onPredict(result);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleBatch = async () => {
    if (!batchFile) return;
    setBatchLoading(true);
    setBatchError(null);
    setBatchResult(null);
    try {
      const result = await batchPredict(batchFile);
      setBatchResult(result);
    } catch (e) {
      setBatchError(e.message);
    } finally {
      setBatchLoading(false);
    }
  };

  const catColor = (cat) => cat === "High" ? tokens.accentGreen : cat === "Moderate" ? tokens.accentGold : tokens.accentRed;

  return (
    <section style={{ padding: "80px 32px" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <SectionLabel>Prediction Engine</SectionLabel>
        <h2 style={{ fontSize: "clamp(24px,3vw,38px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace", marginBottom: 8 }}>
          Geological Exploration Form
        </h2>
        <p style={{ fontSize: 14, color: tokens.textSecondary, marginBottom: 40 }}>
          Enter all geological and geophysical parameters to run a live ML prediction.
        </p>

        {/* ─── Form Grid ─── */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 20, marginBottom: 28 }}>
          <FormGroup title="⬡ GEOLOGICAL INPUTS" color={tokens.accentCyan}>
            <FieldInput label="Rock Type" name="rock_type" value={form.rock_type} onChange={setField} type="select" min={ROCK_TYPES} />
            <FieldInput label="Tectonic Setting" name="tectonic_setting" value={form.tectonic_setting} onChange={setField} type="select" min={TECTONIC} />
            <FieldInput label="Soil Type" name="soil_type" value={form.soil_type} onChange={setField} type="select" min={SOILS} />
            <FieldInput label="Climate Class" name="climate_class" value={form.climate_class} onChange={setField} type="select" min={CLIMATES} />
            <FieldInput label="Drainage Pattern" name="drainage_pattern" value={form.drainage_pattern} onChange={setField} type="select" min={DRAINAGES} />
            <FieldInput label="Elevation (m)" name="elevation_m" value={form.elevation_m} onChange={setField} min={0} max={5000} step={10} />
          </FormGroup>

          <FormGroup title="◈ STRUCTURAL INPUTS" color={tokens.accentGold}>
            <FieldInput label="Fault Distance (km)" name="fault_distance_km" value={form.fault_distance_km} onChange={setField} min={0} max={200} step={0.5} />
            <FieldInput label="Fault Density" name="fault_density" value={form.fault_density} onChange={setField} min={0} max={20} step={0.1} />
            <FieldInput label="Lineament Density" name="lineament_density" value={form.lineament_density} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Circularity Index" name="circularity_index" value={form.circularity_index} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Radial Drainage Score" name="radial_drainage_score" value={form.radial_drainage_score} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Slope (°)" name="slope_deg" value={form.slope_deg} onChange={setField} min={0} max={90} step={0.5} />
          </FormGroup>

          <FormGroup title="📡 GEOPHYSICAL INPUTS" color={tokens.accentViolet}>
            <FieldInput label="Magnetic Anomaly (nT)" name="magnetic_anomaly" value={form.magnetic_anomaly} onChange={setField} min={0} max={200} step={1} />
            <FieldInput label="Radiometric Anomaly" name="radiometric_anomaly" value={form.radiometric_anomaly} onChange={setField} min={0} max={200} step={1} />
            <FieldInput label="Thorium (ppm)" name="th_ppm" value={form.th_ppm} onChange={setField} min={0} max={500} step={1} />
            <FieldInput label="Uranium (ppm)" name="u_ppm" value={form.u_ppm} onChange={setField} min={0} max={200} step={0.5} />
            <FieldInput label="Potassium (%)" name="k_pct" value={form.k_pct} onChange={setField} min={0} max={15} step={0.1} />
            <FieldInput label="Terrain Roughness" name="terrain_roughness" value={form.terrain_roughness} onChange={setField} min={0} max={1} step={0.01} />
          </FormGroup>

          <FormGroup title="🌿 ENVIRONMENTAL INPUTS" color={tokens.accentGreen}>
            <FieldInput label="Rainfall (mm/yr)" name="rainfall_mm" value={form.rainfall_mm} onChange={setField} min={0} max={10000} step={50} />
            <FieldInput label="Temperature (°C)" name="temperature_c" value={form.temperature_c} onChange={setField} min={-30} max={60} step={0.5} />
            <FieldInput label="Weathering Intensity" name="weathering_intensity" value={form.weathering_intensity} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Distance to Coast (km)" name="distance_to_coast_km" value={form.distance_to_coast_km} onChange={setField} min={0} max={2000} step={5} />
          </FormGroup>

          <FormGroup title="🔬 SURFACE ALTERATION" color="#ff6b35">
            <FieldInput label="Iron-Oxide Index" name="iron_oxide_index" value={form.iron_oxide_index} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Silica-Clay Index" name="silica_clay_index" value={form.silica_clay_index} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Clay-Rich Score" name="clay_rich_score" value={form.clay_rich_score} onChange={setField} min={0} max={1} step={0.01} />
            <FieldInput label="Heavy Mineral Sand" name="heavy_mineral_sand_score" value={form.heavy_mineral_sand_score} onChange={setField} min={0} max={1} step={0.01} />
          </FormGroup>
        </div>

        {/* ─── Error + CTA ─── */}
        {error && (
          <div style={{ background: "rgba(255,71,87,0.1)", border: `1px solid rgba(255,71,87,0.3)`, borderRadius: 8, padding: "12px 20px", marginBottom: 20, color: "#ff8a8a", fontFamily: "monospace", fontSize: 13 }}>
            ⚠ {error}
          </div>
        )}
        <div style={{ display: "flex", justifyContent: "center", gap: 16, marginBottom: 60, flexWrap: "wrap" }}>
          <button onClick={() => setForm(DEFAULT_FORM)}
            style={{ background: "transparent", color: tokens.textSecondary, border: `1px solid ${tokens.border}`, borderRadius: 8, padding: "12px 28px", fontFamily: "monospace", fontSize: 13, cursor: "pointer", letterSpacing: 1 }}>
            ↺ Reset Defaults
          </button>
          <button onClick={handlePredict} disabled={loading}
            style={{
              background: loading ? "rgba(0,212,255,0.08)" : "linear-gradient(135deg,#00d4ff,#0050a0)",
              color: loading ? tokens.textSecondary : "#030c14",
              border: loading ? `1px solid ${tokens.border}` : "none",
              borderRadius: 9, padding: "14px 48px",
              fontWeight: 800, fontSize: 15, fontFamily: "monospace", cursor: loading ? "default" : "pointer",
              letterSpacing: 2, boxShadow: loading ? "none" : "0 0 28px rgba(0,212,255,0.3)",
              transition: "all 0.3s",
            }}>
            {loading ? "⟳ RUNNING ML MODEL…" : "▶ PREDICT PROSPECTIVITY"}
          </button>
        </div>

        {/* ─── Batch Upload ─── */}
        <div style={{ borderTop: `1px solid ${tokens.border}`, paddingTop: 48 }}>
          <SectionLabel>Batch Prediction</SectionLabel>
          <h3 style={{ fontSize: 22, fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace", marginBottom: 8 }}>
            CSV Batch Upload
          </h3>
          <p style={{ fontSize: 13, color: tokens.textSecondary, marginBottom: 24 }}>
            Upload a CSV with multiple geological locations. Download the template first to see the expected format.
          </p>
          <GlassCard style={{ padding: 28 }}>
            <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", marginBottom: 16 }}>
              <label style={{
                display: "flex", alignItems: "center", gap: 10, cursor: "pointer",
                background: "rgba(0,20,40,0.7)", border: `1px dashed ${tokens.borderBright}`,
                borderRadius: 8, padding: "12px 20px", flex: 1, minWidth: 200,
              }}>
                <span style={{ fontSize: 18 }}>📁</span>
                <span style={{ fontSize: 13, color: batchFile ? tokens.accentCyan : tokens.textMuted, fontFamily: "monospace" }}>
                  {batchFile ? batchFile.name : "Click to upload CSV…"}
                </span>
                <input type="file" accept=".csv" style={{ display: "none" }} onChange={e => setBatchFile(e.target.files?.[0] || null)} />
              </label>
              <a href={getBatchTemplateUrl()} download="georee_template.csv"
                style={{ fontSize: 12, color: tokens.accentGold, fontFamily: "monospace", textDecoration: "none", border: `1px solid rgba(240,165,0,0.3)`, borderRadius: 6, padding: "8px 14px" }}>
                ⬇ Download Template
              </a>
              <button onClick={handleBatch} disabled={!batchFile || batchLoading}
                style={{
                  background: batchFile && !batchLoading ? "rgba(0,212,255,0.12)" : "transparent",
                  color: batchFile ? tokens.accentCyan : tokens.textMuted,
                  border: `1px solid ${batchFile ? tokens.borderBright : tokens.border}`,
                  borderRadius: 7, padding: "10px 24px", fontFamily: "monospace", fontSize: 13,
                  cursor: batchFile && !batchLoading ? "pointer" : "default", fontWeight: 700,
                }}>
                {batchLoading ? "⟳ Processing…" : "▶ Run Batch"}
              </button>
            </div>

            {batchError && (
              <div style={{ color: "#ff8a8a", fontFamily: "monospace", fontSize: 12, padding: "8px 12px", background: "rgba(255,71,87,0.08)", borderRadius: 6, marginBottom: 12 }}>
                ⚠ {batchError}
              </div>
            )}

            {batchResult && (
              <div>
                <div style={{ display: "flex", gap: 20, marginBottom: 16, flexWrap: "wrap" }}>
                  {[
                    { label: "Total", val: batchResult.total_rows, color: tokens.accentCyan },
                    { label: "High Potential", val: batchResult.summary.high_potential, color: tokens.accentGreen },
                    { label: "Moderate", val: batchResult.summary.moderate_potential, color: tokens.accentGold },
                    { label: "Low", val: batchResult.summary.low_potential, color: tokens.accentRed },
                    { label: "Avg. Probability", val: `${(batchResult.summary.average_probability * 100).toFixed(1)}%`, color: tokens.accentViolet },
                  ].map(s => (
                    <GlassCard key={s.label} style={{ padding: "12px 20px", textAlign: "center" }}>
                      <div style={{ fontSize: 22, fontWeight: 800, color: s.color, fontFamily: "monospace" }}>{s.val}</div>
                      <div style={{ fontSize: 10, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 1.5 }}>{s.label.toUpperCase()}</div>
                    </GlassCard>
                  ))}
                </div>
                <div style={{ overflowX: "auto", maxHeight: 300, overflowY: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "monospace", fontSize: 12 }}>
                    <thead>
                      <tr style={{ borderBottom: `1px solid ${tokens.border}` }}>
                        {["rock_type","prediction","score_pct","probability","confidence_pct","prior_score"].map(col => (
                          <th key={col} style={{ padding: "8px 12px", color: tokens.textSecondary, textAlign: "left", fontWeight: 600, letterSpacing: 1, whiteSpace: "nowrap" }}>
                            {col.replace(/_/g," ").toUpperCase()}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {batchResult.results.slice(0, 50).map((row, i) => (
                        <tr key={i} style={{ borderBottom: `1px solid rgba(0,180,255,0.05)` }}>
                          {["rock_type","prediction","score_pct","probability","confidence_pct","prior_score"].map(col => (
                            <td key={col} style={{ padding: "7px 12px", color: col === "prediction" ? catColor(row.category) : tokens.textSecondary }}>
                              {row[col] !== undefined ? (typeof row[col] === "number" ? row[col].toFixed(2) : row[col]) : "—"}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {batchResult.total_rows > 50 && (
                  <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", marginTop: 8 }}>
                    Showing first 50 of {batchResult.total_rows} rows.
                  </div>
                )}
              </div>
            )}
          </GlassCard>
        </div>
      </div>
    </section>
  );
}

function ResultsSection({ data }) {
  const score = data?.score ?? 78;
  const probability = data?.probability ?? 0.812;
  const cat = data?.category ?? "HIGH";
  const confidence = data?.confidence ?? 87;
  const priorScores = data?.prior_scores ?? { lithology: 0.91, structure: 0.82, geophysics: 0.78, alteration: 0.74, weathering: 0.62, placer: 0.44 };
  const shapValues = data?.shap_values ?? shapData;
  const featureImp = data?.feature_importance ?? [];
  const topPos = data?.top_positive_features ?? [];
  const topNeg = data?.top_negative_features ?? [];
  const modelProbs = data?.model_probabilities ?? { logistic: 0.78, random_forest: 0.86, ensemble: 0.83 };
  const uncertainty = data?.uncertainty ?? 0.04;

  const catMap = {
    HIGH: { label: "HIGH POTENTIAL", color: "#00ff9d", bg: "rgba(0,255,157,0.08)" },
    MEDIUM: { label: "MODERATE POTENTIAL", color: "#f0a500", bg: "rgba(240,165,0,0.08)" },
    LOW: { label: "LOW POTENTIAL", color: "#ff4757", bg: "rgba(255,71,87,0.08)" },
  };
  const category = catMap[cat] || catMap.HIGH;
  const statusColor = (s) => s === "High" ? "#00ff9d" : s === "Medium" ? "#f0a500" : "#ff4757";

  return (
    <section style={{ padding: "80px 32px" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <SectionLabel>Prediction Output</SectionLabel>
        <h2 style={{ fontSize: "clamp(24px,3vw,38px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace", marginBottom: 40 }}>
          Prospectivity Analysis Results
        </h2>

        {/* Top row: gauge + probability + category */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(220px,1fr))", gap: 24, marginBottom: 28 }}>
          <GlassCard style={{ padding: 28, display: "flex", flexDirection: "column", alignItems: "center" }} glow>
            <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 8 }}>PROSPECTIVITY SCORE</div>
            <ProspectivityGauge score={score} />
          </GlassCard>

          <GlassCard style={{ padding: 28, display: "flex", flexDirection: "column", justifyContent: "center", gap: 20 }}>
            <div>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 8 }}>ENSEMBLE PROBABILITY</div>
              <div style={{ fontSize: 44, fontWeight: 900, color: tokens.accentCyan, fontFamily: "monospace" }}>
                {(probability * 100).toFixed(1)}%
              </div>
              <div style={{ marginTop: 8, height: 6, borderRadius: 3, background: "rgba(255,255,255,0.05)" }}>
                <div style={{ height: "100%", width: `${probability * 100}%`, background: "linear-gradient(90deg,#0066aa,#00d4ff)", borderRadius: 3 }} />
              </div>
            </div>
            <div>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 8 }}>CONFIDENCE SCORE</div>
              <div style={{ fontSize: 24, fontWeight: 700, color: tokens.accentGreen, fontFamily: "monospace" }}>{confidence.toFixed(1)}%</div>
            </div>
            <div>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 6 }}>MODEL BREAKDOWN</div>
              {Object.entries(modelProbs).map(([k, v]) => (
                <div key={k} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                  <span style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace" }}>{k.replace(/_/g," ").toUpperCase()}</span>
                  <span style={{ fontSize: 11, color: tokens.accentCyan, fontFamily: "monospace", fontWeight: 700 }}>{(v*100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </GlassCard>

          <GlassCard style={{ padding: 28, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", background: category.bg }}>
            <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 12 }}>PROSPECTIVITY CATEGORY</div>
            <div style={{ fontSize: 42 }}>⬡</div>
            <div style={{ fontSize: 18, fontWeight: 800, color: category.color, fontFamily: "monospace", letterSpacing: 2, marginTop: 8 }}>
              {category.label}
            </div>
            <div style={{ marginTop: 16, width: "100%" }}>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 1.5, marginBottom: 8 }}>GEOLOGICAL PRIOR SCORES</div>
              {Object.entries(priorScores).map(([k, v]) => (
                <div key={k} style={{ marginBottom: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                    <span style={{ fontSize: 10, color: tokens.textSecondary, fontFamily: "monospace" }}>{k.toUpperCase()}</span>
                    <span style={{ fontSize: 10, color: category.color, fontFamily: "monospace", fontWeight: 700 }}>{(v*100).toFixed(0)}%</span>
                  </div>
                  <div style={{ height: 3, borderRadius: 2, background: "rgba(255,255,255,0.06)" }}>
                    <div style={{ height: "100%", width: `${v*100}%`, background: category.color, borderRadius: 2, opacity: 0.7 }} />
                  </div>
                </div>
              ))}
            </div>
          </GlassCard>
        </div>

        {/* Feature table + SHAP */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1.4fr", gap: 28, marginBottom: 28 }}>
          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentGold, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>⬟ FEATURE VALUES</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 0 }}>
              {featureTableData.map((row, i) => (
                <div key={i} style={{
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                  padding: "9px 0", borderBottom: i < featureTableData.length - 1 ? `1px solid ${tokens.border}` : "none",
                }}>
                  <span style={{ fontSize: 12, color: tokens.textSecondary, fontFamily: "monospace" }}>{row.param}</span>
                  <span style={{ fontSize: 12, color: tokens.textPrimary, fontFamily: "monospace" }}>{row.value}</span>
                  <span style={{
                    fontSize: 10, fontFamily: "monospace", fontWeight: 700,
                    color: statusColor(row.status), background: `${statusColor(row.status)}15`,
                    padding: "2px 8px", borderRadius: 4,
                  }}>{row.status}</span>
                </div>
              ))}
            </div>
          </GlassCard>

          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentViolet, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>◈ SHAP FEATURE IMPORTANCE</h3>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={shapValues.length ? shapValues : shapData} layout="vertical" margin={{ left: 8, right: 30 }}>
                <CartesianGrid strokeDasharray="2 4" stroke="rgba(0,180,255,0.08)" />
                <XAxis type="number" tick={{ fontSize: 10, fill: tokens.textMuted, fontFamily: "monospace" }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 9, fill: tokens.textSecondary, fontFamily: "monospace" }} width={148} />
                <Tooltip
                  contentStyle={{ background: tokens.bgCard, border: `1px solid ${tokens.border}`, borderRadius: 8, fontFamily: "monospace", fontSize: 11 }}
                  formatter={(v) => [v.toFixed(3), "SHAP"]}
                />
                <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                  {(shapValues.length ? shapValues : shapData).map((d, i) => <Cell key={i} fill={d.shap >= 0 ? "#00d4ff" : "#ff4757"} opacity={0.85} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>

            {/* Positive / Negative driver cards */}
            {(topPos.length > 0 || topNeg.length > 0) && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginTop: 16 }}>
                <div style={{ background: "rgba(0,255,157,0.04)", border: "1px solid rgba(0,255,157,0.15)", borderRadius: 8, padding: 12 }}>
                  <div style={{ fontSize: 10, color: tokens.accentGreen, fontFamily: "monospace", letterSpacing: 2, marginBottom: 8 }}>▲ POSITIVE DRIVERS</div>
                  {topPos.map((f, i) => (
                    <div key={i} style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace", marginBottom: 4 }}>
                      <span style={{ color: tokens.accentGreen }}>+</span> {f.feature}
                    </div>
                  ))}
                </div>
                <div style={{ background: "rgba(255,71,87,0.04)", border: "1px solid rgba(255,71,87,0.15)", borderRadius: 8, padding: 12 }}>
                  <div style={{ fontSize: 10, color: tokens.accentRed, fontFamily: "monospace", letterSpacing: 2, marginBottom: 8 }}>▼ NEGATIVE DRIVERS</div>
                  {topNeg.map((f, i) => (
                    <div key={i} style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace", marginBottom: 4 }}>
                      <span style={{ color: tokens.accentRed }}>−</span> {f.feature}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </GlassCard>
        </div>

        {/* Radar + Explanation */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 28 }}>
          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentCyan, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>⬡ MULTI-EVIDENCE RADAR</h3>
            <ResponsiveContainer width="100%" height={240}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(0,180,255,0.2)" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: tokens.textSecondary, fontSize: 11, fontFamily: "monospace" }} />
                <PolarRadiusAxis domain={[0, 100]} tick={{ fill: tokens.textMuted, fontSize: 9 }} />
                <Radar dataKey="value" stroke="#00d4ff" fill="#00d4ff" fillOpacity={0.2} dot={{ r: 3, fill: "#00d4ff" }} />
              </RadarChart>
            </ResponsiveContainer>
          </GlassCard>

          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentGreen, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>🔍 PREDICTION EXPLANATION</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {[
                { icon: "⬡", text: "Carbonatite / alkaline host rock presence is the single strongest positive driver (SHAP +0.38), consistent with known REE-enriched intrusive systems.", color: "#00d4ff" },
                { icon: "◈", text: "Elevated Thorium Anomaly Index (TAI = 0.76) confirms magmatic fractionation and REE accessory mineral assemblage.", color: "#f0a500" },
                { icon: "⬟", text: "Magnetic anomaly of +42 nT indicates concealed intrusive body at depth, structurally aligned with surface fault network.", color: "#8b5cf6" },
                { icon: "◇", text: "Fault proximity (1.8 km) provides necessary fluid pathway. Intersection of two regional lineaments noted within 3 km radius.", color: "#00ff9d" },
              ].map((item, i) => (
                <div key={i} style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
                  <span style={{ fontSize: 16, color: item.color, flexShrink: 0 }}>{item.icon}</span>
                  <p style={{ fontSize: 13, color: tokens.textSecondary, lineHeight: 1.65, margin: 0 }}>{item.text}</p>
                </div>
              ))}
            </div>
          </GlassCard>
        </div>
      </div>
    </section>
  );
}

function GISMapSection() {
  const [layers, setLayers] = useState(geologicalLayers);
  const toggleLayer = (id) => setLayers(prev => prev.map(l => l.id === id ? { ...l, active: !l.active } : l));

  return (
    <section style={{ padding: "80px 32px" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <SectionLabel>Geospatial Intelligence</SectionLabel>
        <h2 style={{ fontSize: "clamp(24px,3vw,38px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace", marginBottom: 40 }}>
          Interactive GIS Prospectivity Map
        </h2>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 240px", gap: 24, alignItems: "start" }}>
          <GlassCard style={{ overflow: "hidden" }} glow>
            <div style={{ borderBottom: `1px solid ${tokens.border}`, padding: "12px 20px", display: "flex", alignItems: "center", gap: 12 }}>
              <span style={{ width: 8, height: 8, borderRadius: "50%", background: "#00ff9d", display: "inline-block", boxShadow: "0 0 8px #00ff9d" }} />
              <span style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace", letterSpacing: 2 }}>LIVE MAP · REE EXPLORATION ZONE · ~23°N 75°E</span>
            </div>
            <MockGISMap layers={layers} />
            <div style={{ padding: "10px 20px", borderTop: `1px solid ${tokens.border}`, display: "flex", gap: 20, flexWrap: "wrap" }}>
              {[
                { color: "#00d4ff", label: "Carbonatite" },
                { color: "#ff4757", label: "Fault Lines" },
                { color: "#00ff9d", label: "Prospectivity" },
                { color: "#f0a500", label: "Magnetic" },
                { color: "#8b5cf6", label: "Radiometric" },
              ].map(l => (
                <div key={l.label} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: l.color, display: "inline-block" }} />
                  <span style={{ fontSize: 10, color: tokens.textMuted, fontFamily: "monospace" }}>{l.label}</span>
                </div>
              ))}
            </div>
          </GlassCard>

          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <GlassCard style={{ padding: 20 }}>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 14 }}>GEOLOGICAL LAYERS</div>
              {layers.map(l => (
                <div key={l.id} onClick={() => toggleLayer(l.id)}
                  style={{
                    display: "flex", alignItems: "center", gap: 10, padding: "8px 0",
                    cursor: "pointer", borderBottom: `1px solid ${tokens.border}`,
                    opacity: l.active ? 1 : 0.4, transition: "opacity 0.2s",
                  }}>
                  <div style={{
                    width: 28, height: 14, borderRadius: 7,
                    background: l.active ? l.color : tokens.textMuted,
                    position: "relative", transition: "background 0.3s",
                  }}>
                    <div style={{
                      width: 10, height: 10, borderRadius: "50%", background: "#fff",
                      position: "absolute", top: 2, left: l.active ? 16 : 2, transition: "left 0.3s",
                    }} />
                  </div>
                  <span style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace", lineHeight: 1.3 }}>{l.label}</span>
                </div>
              ))}
            </GlassCard>

            <GlassCard style={{ padding: 20 }}>
              <div style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace", letterSpacing: 2, marginBottom: 14 }}>MAP STATS</div>
              {[
                { label: "Anomaly Zones", val: "7" },
                { label: "Fault Segments", val: "5" },
                { label: "High-Prob Pixels", val: "18%" },
                { label: "Survey Coverage", val: "94%" },
              ].map(s => (
                <div key={s.label} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: `1px solid ${tokens.border}` }}>
                  <span style={{ fontSize: 11, color: tokens.textSecondary, fontFamily: "monospace" }}>{s.label}</span>
                  <span style={{ fontSize: 12, color: tokens.accentCyan, fontFamily: "monospace", fontWeight: 700 }}>{s.val}</span>
                </div>
              ))}
            </GlassCard>
          </div>
        </div>
      </div>
    </section>
  );
}

function MetricsSection() {
  return (
    <section style={{ padding: "80px 32px", background: "rgba(0,30,55,0.18)" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <SectionLabel>Model Performance</SectionLabel>
        <h2 style={{ fontSize: "clamp(24px,3vw,38px)", fontWeight: 800, color: tokens.textPrimary, fontFamily: "monospace", marginBottom: 40 }}>
          Validation Metrics
        </h2>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(180px,1fr))", gap: 20, marginBottom: 36 }}>
          {modelMetrics.map(m => <MetricCard key={m.name} {...m} />)}
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 28 }}>
          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentCyan, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>ROC CURVE</h3>
            <ResponsiveContainer width="100%" height={240}>
              <AreaChart data={rocData} margin={{ left: -10 }}>
                <defs>
                  <linearGradient id="rocGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="2 4" stroke="rgba(0,180,255,0.08)" />
                <XAxis dataKey="fpr" tick={{ fontSize: 9, fill: tokens.textMuted, fontFamily: "monospace" }} label={{ value: "FPR", position: "insideBottom", offset: -2, fill: tokens.textMuted, fontSize: 10 }} />
                <YAxis tick={{ fontSize: 9, fill: tokens.textMuted, fontFamily: "monospace" }} />
                <Tooltip contentStyle={{ background: tokens.bgCard, border: `1px solid ${tokens.border}`, borderRadius: 8, fontFamily: "monospace", fontSize: 11 }} />
                <Area type="monotone" dataKey="tpr" stroke="#00d4ff" fill="url(#rocGrad)" strokeWidth={2} name="Model (AUC=0.942)" dot={false} />
                <Line type="linear" dataKey="random" stroke="rgba(255,255,255,0.2)" strokeDasharray="4 4" strokeWidth={1} name="Random" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </GlassCard>

          <GlassCard style={{ padding: 28 }}>
            <h3 style={{ fontSize: 13, color: tokens.accentGold, fontFamily: "monospace", letterSpacing: 2, marginBottom: 18 }}>DEPOSIT TYPE DISTRIBUTION</h3>
            <div style={{ display: "flex", alignItems: "center", gap: 28, flexWrap: "wrap" }}>
              <ResponsiveContainer width={180} height={180}>
                <PieChart>
                  <Pie data={depositTypes} cx="50%" cy="50%" innerRadius={52} outerRadius={80} dataKey="value" paddingAngle={2}>
                    {depositTypes.map((d, i) => <Cell key={i} fill={d.color} opacity={0.85} />)}
                  </Pie>
                </PieChart>
              </ResponsiveContainer>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {depositTypes.map(d => (
                  <div key={d.name} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span style={{ width: 10, height: 10, borderRadius: 2, background: d.color, display: "inline-block" }} />
                    <span style={{ fontSize: 12, color: tokens.textSecondary, fontFamily: "monospace" }}>{d.name}</span>
                    <span style={{ fontSize: 12, color: d.color, fontFamily: "monospace", fontWeight: 700, marginLeft: "auto" }}>{d.value}%</span>
                  </div>
                ))}
              </div>
            </div>
          </GlassCard>
        </div>
      </div>
    </section>
  );
}

function Footer({ setActiveSection }) {
  const links = [
    { title: "Methodology", items: ["Data Sources", "Feature Engineering", "ML Framework", "XAI (SHAP)"] },
    { title: "Platform", items: ["GIS Map", "Prediction API", "Model Metrics", "Documentation"] },
    { title: "Research", items: ["REE Deposits", "Carbonatite Systems", "Ion-Adsorption Clay", "Placer Systems"] },
    { title: "Contact", items: ["GitHub Repository", "Research Team", "API Access", "References"] },
  ];
  return (
    <footer style={{ borderTop: `1px solid ${tokens.border}`, background: "rgba(2,8,14,0.95)", padding: "60px 32px 32px" }}>
      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1.5fr repeat(4,1fr)", gap: 40, marginBottom: 48, flexWrap: "wrap" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 16 }}>
              <div style={{ width: 28, height: 28, borderRadius: 6, background: "linear-gradient(135deg,#00d4ff,#0066aa)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 13 }}>⬡</div>
              <span style={{ fontWeight: 800, fontSize: 16, color: tokens.textPrimary, fontFamily: "monospace", letterSpacing: 1 }}>
                GeoREE <span style={{ color: tokens.accentCyan }}>AI</span>
              </span>
            </div>
            <p style={{ fontSize: 13, color: tokens.textMuted, lineHeight: 1.7, maxWidth: 260 }}>
              Multi-source ML platform for rare earth element prospectivity mapping. Built on research by Tapasya Bhattacharjee, NIT Silchar, June 2026.
            </p>
          </div>
          {links.map(col => (
            <div key={col.title}>
              <div style={{ fontSize: 11, color: tokens.accentCyan, fontFamily: "monospace", letterSpacing: 2, marginBottom: 14 }}>{col.title.toUpperCase()}</div>
              {col.items.map(item => (
                <div key={item} style={{ fontSize: 13, color: tokens.textMuted, marginBottom: 8, cursor: "pointer" }}
                  onMouseEnter={e => e.target.style.color = tokens.textSecondary}
                  onMouseLeave={e => e.target.style.color = tokens.textMuted}>
                  {item}
                </div>
              ))}
            </div>
          ))}
        </div>
        <div style={{ borderTop: `1px solid ${tokens.border}`, paddingTop: 24, display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <span style={{ fontSize: 12, color: tokens.textMuted, fontFamily: "monospace" }}>
            © 2026 GeoREE AI · Research Report: Multi-Source RS & ML for REE Prospectivity Mapping
          </span>
          <div style={{ display: "flex", gap: 20 }}>
            {["USGS 2019", "Woodruff 2017", "Russo 2025", "Sun 2024"].map(ref => (
              <span key={ref} style={{ fontSize: 11, color: tokens.textMuted, fontFamily: "monospace" }}>{ref}</span>
            ))}
          </div>
        </div>
      </div>
    </footer>
  );
}

// ═══════════════════════════════════════════════════════════════
// APP ROOT
// ═══════════════════════════════════════════════════════════════
export default function GeoREEApp() {
  const [activeSection, setActiveSection] = useState("Home");
  const [showResults, setShowResults] = useState(false);
  const [predictionData, setPredictionData] = useState(null);

  const sectionRef = useRef({});

  const scrollTo = useCallback((id) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  useEffect(() => {
    const sectionMap = {
      "Home": "sec-home",
      "Features": "sec-features",
      "Workflow": "sec-workflow",
      "Dashboard": "sec-dashboard",
      "Results": "sec-results",
      "GIS Map": "sec-map",
      "Metrics": "sec-metrics",
    };
    if (sectionMap[activeSection]) scrollTo(sectionMap[activeSection]);
  }, [activeSection, scrollTo]);

  const handlePredict = (result) => {
    setPredictionData(result);
    setShowResults(true);
    setActiveSection("Results");
  };

  return (
    <div style={{ background: tokens.bg, minHeight: "100vh", color: tokens.textPrimary, fontFamily: "system-ui, sans-serif" }}>
      <NavBar activeSection={activeSection} setActiveSection={setActiveSection} />

      <div id="sec-home"><HeroSection setActiveSection={setActiveSection} /></div>
      <div id="sec-features"><FeaturesSection /></div>
      <div id="sec-workflow"><WorkflowSection /></div>
      <div id="sec-dashboard">
        <PredictionDashboard onPredict={handlePredict} />
      </div>
      <div id="sec-results">
        {showResults && predictionData
          ? <ResultsSection data={predictionData} />
          : (
            <div style={{ padding: "60px 32px", textAlign: "center" }}>
              <GlassCard style={{ padding: 48, maxWidth: 520, margin: "0 auto", display: "inline-block" }}>
                <div style={{ fontSize: 40, marginBottom: 16 }}>⬡</div>
                <h3 style={{ fontSize: 18, color: tokens.textSecondary, fontFamily: "monospace" }}>
                  Run a prediction to see results
                </h3>
                <p style={{ fontSize: 14, color: tokens.textMuted, marginTop: 8 }}>
                  Fill in the geological form in the Prediction Engine and click Predict Prospectivity.
                </p>
              </GlassCard>
            </div>
          )
        }
      </div>
      <div id="sec-map"><GISMapSection /></div>
      <div id="sec-metrics"><MetricsSection /></div>
      <Footer setActiveSection={setActiveSection} />
    </div>
  );
}
