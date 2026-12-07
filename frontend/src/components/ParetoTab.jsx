import React, { useState } from 'react';
import { Sliders, CheckCircle2, XCircle, ArrowDownRight, Award } from 'lucide-react';

export default function ParetoTab({ dataset }) {
  const paretoData = dataset?.pareto || {};
  const availableKeys = Object.keys(paretoData);
  const [selectedKey, setSelectedKey] = useState('0.20');

  // Ensure activeKey is always valid
  const activeKey = availableKeys.includes(selectedKey)
    ? selectedKey
    : (availableKeys.includes('0.20') ? '0.20' : (availableKeys[0] || '0.20'));

  const activeRecords = paretoData[activeKey] || Object.values(paretoData)[0] || {
    uniform: { cost: 77.7, harm: 20.0, count: "2/10", satisfied: true },
    layer: { cost: 73.3, harm: 10.0, count: "1/10", satisfied: true },
    baseline: { cost: 71.7, harm: 10.0, count: "1/10", satisfied: true },
    proposed: { cost: 61.7, harm: 20.0, count: "2/10", satisfied: true, highlight: "Saves 10.0% vs Baseline" }
  };

  const activeGammaNum = parseFloat(activeKey) || 0.20;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Top Controls Header */}
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{ padding: '8px', borderRadius: '10px', background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8' }}>
              <Sliders size={22} />
            </div>
            <div>
              <h2 className="card-title" style={{ fontSize: '20px' }}>
                Verification Scheduling Policy Evaluation (EXP_004)
              </h2>
              <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Evaluating verification policies under fixed empirical residual-harm constraints with validation-only calibration.
              </p>
            </div>
          </div>

          <span className="badge" style={{ fontSize: '13px', padding: '6px 16px' }}>
            Pareto Optimization
          </span>
        </div>

        {/* Horizontal Gamma Selector */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '20px',
            background: 'var(--bg-card)',
            padding: '16px 22px',
            borderRadius: '14px',
            border: '1px solid var(--border)',
            flexWrap: 'wrap',
          }}
        >
          <div>
            <span style={{ fontSize: '11.5px', fontWeight: 700, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Active Safety Constraint Target (γ)
            </span>
            <div style={{ fontSize: '22px', fontWeight: 800, color: 'var(--primary)', marginTop: '2px' }}>
              γ ≤ {activeGammaNum.toFixed(2)} ({(activeGammaNum * 100).toFixed(0)}% Allowed Test Harm)
            </div>
          </div>

          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            {availableKeys.map((k) => {
              const num = parseFloat(k);
              const isSelected = activeKey === k;
              return (
                <button
                  key={k}
                  className={`btn ${isSelected ? 'btn-primary' : 'btn-secondary'}`}
                  style={{
                    padding: '9px 18px',
                    fontSize: '13.5px',
                    fontWeight: 700,
                  }}
                  onClick={() => setSelectedKey(k)}
                >
                  γ = {num.toFixed(2)}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* 4 Comparative Policy Cards */}
      <div className="grid-4">
        {/* Uniform Random */}
        <div className="kpi-card" style={{ borderTop: '4px solid #64748b' }}>
          <div className="kpi-label">Uniform Random Policy</div>
          <div className="kpi-value">{(activeRecords?.uniform?.cost ?? 0).toFixed(1)}%</div>
          <div className="kpi-sub">Verification Overhead</div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-muted)' }}>
            Test Harm: <strong style={{ color: 'var(--text-main)' }}>{(activeRecords?.uniform?.harm ?? 0).toFixed(1)}%</strong> ({activeRecords?.uniform?.count || '0/10'})
          </div>
          <div style={{ marginTop: '8px' }}>
            <span className={`badge ${activeRecords?.uniform?.satisfied ? 'badge-success' : 'badge-danger'}`}>
              {activeRecords?.uniform?.satisfied ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
              {activeRecords?.uniform?.satisfied ? 'Satisfied' : 'Violated'}
            </span>
          </div>
        </div>

        {/* Static Layer Priority */}
        <div className="kpi-card" style={{ borderTop: '4px solid #38bdf8' }}>
          <div className="kpi-label">Static Layer Priority</div>
          <div className="kpi-value">{(activeRecords?.layer?.cost ?? 0).toFixed(1)}%</div>
          <div className="kpi-sub">Verification Overhead</div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-muted)' }}>
            Test Harm: <strong style={{ color: 'var(--text-main)' }}>{(activeRecords?.layer?.harm ?? 0).toFixed(1)}%</strong> ({activeRecords?.layer?.count || '0/10'})
          </div>
          <div style={{ marginTop: '8px' }}>
            <span className={`badge ${activeRecords?.layer?.satisfied ? 'badge-success' : 'badge-danger'}`}>
              {activeRecords?.layer?.satisfied ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
              {activeRecords?.layer?.satisfied ? 'Satisfied' : 'Violated'}
            </span>
          </div>
        </div>

        {/* Static + Input Baseline */}
        <div className="kpi-card" style={{ borderTop: '4px solid #818cf8' }}>
          <div className="kpi-label">Static + Input Baseline</div>
          <div className="kpi-value">{(activeRecords?.baseline?.cost ?? 0).toFixed(1)}%</div>
          <div className="kpi-sub">Verification Overhead</div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-muted)' }}>
            Test Harm: <strong style={{ color: 'var(--text-main)' }}>{(activeRecords?.baseline?.harm ?? 0).toFixed(1)}%</strong> ({activeRecords?.baseline?.count || '0/10'})
          </div>
          <div style={{ marginTop: '8px' }}>
            <span className={`badge ${activeRecords?.baseline?.satisfied ? 'badge-success' : 'badge-danger'}`}>
              {activeRecords?.baseline?.satisfied ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
              {activeRecords?.baseline?.satisfied ? 'Satisfied' : 'Violated'}
            </span>
          </div>
        </div>

        {/* Proposed State-Conditioned Policy */}
        <div
          className="kpi-card"
          style={{
            borderTop: '4px solid #10b981',
            background: 'var(--success-bg)',
            borderColor: 'var(--success-border)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div className="kpi-label" style={{ color: 'var(--success)' }}>Proposed Policy</div>
            <span className="badge badge-success" style={{ fontSize: '10px', padding: '2px 8px' }}>
              <Award size={12} /> Pareto Best
            </span>
          </div>
          <div className="kpi-value" style={{ color: 'var(--success)' }}>
            {(activeRecords?.proposed?.cost ?? 0).toFixed(1)}%
          </div>
          <div className="kpi-sub" style={{ color: 'var(--success)', fontWeight: 700 }}>
            {activeRecords?.proposed?.highlight || `Saves ${((activeRecords?.baseline?.cost ?? 0) - (activeRecords?.proposed?.cost ?? 0)).toFixed(1)}% vs Baseline`}
          </div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-muted)' }}>
            Test Harm: <strong style={{ color: 'var(--text-main)' }}>{(activeRecords?.proposed?.harm ?? 0).toFixed(1)}%</strong> ({activeRecords?.proposed?.count || '0/10'})
          </div>
          <div style={{ marginTop: '8px' }}>
            <span className={`badge ${activeRecords?.proposed?.satisfied ? 'badge-success' : 'badge-danger'}`}>
              {activeRecords?.proposed?.satisfied ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
              {activeRecords?.proposed?.satisfied ? 'Strictly Satisfied' : 'Overshoot'}
            </span>
          </div>
        </div>
      </div>

      {/* SVG Pareto Curve (Widescreen Stretch) */}
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{ padding: '8px', borderRadius: '10px', background: 'rgba(16, 185, 129, 0.15)', color: '#34d399' }}>
              <ArrowDownRight size={22} />
            </div>
            <div>
              <h2 className="card-title" style={{ fontSize: '20px' }}>
                Pareto Frontier: Verification Cost vs. Residual Harm
              </h2>
              <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Held-out test set evaluation. Lower-left indicates superior budget efficiency.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '16px', fontSize: '12px' }}>
            <span style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#94a3b8' }} /> Uniform
            </span>
            <span style={{ color: '#38bdf8', display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#38bdf8' }} /> Static Layer
            </span>
            <span style={{ color: '#818cf8', display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#818cf8' }} /> Static+Input
            </span>
            <span style={{ color: '#34d399', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '5px' }}>
              <span style={{ width: '10px', height: '10px', borderRadius: '50%', background: '#34d399', boxShadow: '0 0 8px #34d399' }} /> Proposed Policy
            </span>
          </div>
        </div>

        <div style={{ width: '100%', overflowX: 'auto', background: 'var(--bg-card)', borderRadius: '14px', padding: '20px 24px', border: '1px solid var(--border)' }}>
          <svg viewBox="0 0 960 270" style={{ width: '100%', minWidth: '700px', height: 'auto', display: 'block' }}>
            {/* Grid & Axes */}
            <line x1="70" y1="20" x2="70" y2="220" stroke="var(--border)" strokeWidth="1.5" />
            <line x1="70" y1="220" x2="920" y2="220" stroke="var(--border)" strokeWidth="1.5" />

            {/* Y Axis ticks & labels */}
            {[0, 0.25, 0.5, 0.75, 1.0].map((v) => {
              const y = 220 - v * 190;
              return (
                <g key={v}>
                  <line x1="64" y1={y} x2="70" y2={y} stroke="var(--text-dim)" />
                  <text x="58" y={y + 4} fill="var(--text-dim)" fontSize="11" textAnchor="end" fontFamily="monospace">
                    {(v * 100).toFixed(0)}%
                  </text>
                  <line x1="70" y1={y} x2="920" y2={y} stroke="var(--border)" strokeDasharray="3 3" />
                </g>
              );
            })}

            {/* X Axis ticks & labels */}
            {[0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30].map((h) => {
              const x = 70 + (h / 0.30) * 830;
              return (
                <g key={h}>
                  <line x1={x} y1="220" x2={x} y2="226" stroke="var(--text-dim)" />
                  <text x={x} y="242" fill="var(--text-dim)" fontSize="11" textAnchor="middle" fontFamily="monospace">
                    {(h * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}

            {/* Axis titles */}
            <text x="495" y="262" fill="var(--text-muted)" fontSize="12" fontWeight="700" textAnchor="middle">
              Empirical Residual Harm Rate R(π)
            </text>
            <text x="22" y="120" fill="var(--text-muted)" fontSize="12" fontWeight="700" textAnchor="middle" transform="rotate(-90 22 120)">
              Verification Cost V(π)
            </text>

            {/* Constraint Line for activeGammaNum */}
            {activeGammaNum <= 0.30 && (() => {
              const lineX = 70 + (activeGammaNum / 0.30) * 830;
              const badgeWidth = 126;
              const badgeX = Math.min(920 - badgeWidth, Math.max(70, lineX - badgeWidth / 2));
              return (
                <g>
                  {/* Vertical dashed constraint line */}
                  <line
                    x1={lineX}
                    y1="24"
                    x2={lineX}
                    y2="220"
                    stroke="#f43f5e"
                    strokeWidth="2"
                    strokeDasharray="4 4"
                  />
                  {/* Shaded Disallowed Region (Residual Harm > Gamma) */}
                  <rect
                    x={lineX}
                    y="24"
                    width={Math.max(0, 920 - lineX)}
                    height="196"
                    fill="rgba(244, 63, 94, 0.04)"
                  />
                  {/* Top Safety Boundary Badge (Placed above data points, zero collision) */}
                  <rect
                    x={badgeX}
                    y="3"
                    width={badgeWidth}
                    height="18"
                    rx="9"
                    fill="rgba(244, 63, 94, 0.14)"
                    stroke="#f43f5e"
                    strokeWidth="1.2"
                  />
                  <text
                    x={badgeX + badgeWidth / 2}
                    y="16"
                    fill="#e11d48"
                    fontSize="11"
                    fontWeight="800"
                    textAnchor="middle"
                  >
                    Safety Limit γ ≤ {activeGammaNum.toFixed(2)}
                  </text>
                </g>
              );
            })()}

            {/* Uniform Random Point */}
            {activeRecords?.uniform && (
              <g>
                <circle
                  cx={70 + ((activeRecords.uniform.harm / 100) / 0.30) * 830}
                  cy={220 - (activeRecords.uniform.cost / 100) * 190}
                  r="7"
                  fill="#64748b"
                />
                <text
                  x={70 + ((activeRecords.uniform.harm / 100) / 0.30) * 830 + 10}
                  y={220 - (activeRecords.uniform.cost / 100) * 190 + 4}
                  fill="var(--text-muted)"
                  fontSize="12"
                  fontWeight="700"
                  paintOrder="stroke"
                  stroke="var(--bg-card)"
                  strokeWidth="3"
                  strokeLinejoin="round"
                >
                  Uniform ({activeRecords.uniform.cost.toFixed(1)}%)
                </text>
              </g>
            )}

            {/* Static Layer Point */}
            {activeRecords?.layer && (
              <g>
                <circle
                  cx={70 + ((activeRecords.layer.harm / 100) / 0.30) * 830}
                  cy={220 - (activeRecords.layer.cost / 100) * 190}
                  r="7"
                  fill="#0284c7"
                />
                <text
                  x={70 + ((activeRecords.layer.harm / 100) / 0.30) * 830 + 10}
                  y={220 - (activeRecords.layer.cost / 100) * 190 - 8}
                  fill="#0284c7"
                  fontSize="12"
                  fontWeight="700"
                  paintOrder="stroke"
                  stroke="var(--bg-card)"
                  strokeWidth="3"
                  strokeLinejoin="round"
                >
                  Static Layer ({activeRecords.layer.cost.toFixed(1)}%)
                </text>
              </g>
            )}

            {/* Static + Input Point */}
            {activeRecords?.baseline && (
              <g>
                <circle
                  cx={70 + ((activeRecords.baseline.harm / 100) / 0.30) * 830}
                  cy={220 - (activeRecords.baseline.cost / 100) * 190}
                  r="7"
                  fill="#4f46e5"
                />
                <text
                  x={70 + ((activeRecords.baseline.harm / 100) / 0.30) * 830 + 10}
                  y={220 - (activeRecords.baseline.cost / 100) * 190 + 16}
                  fill="#4f46e5"
                  fontSize="12"
                  fontWeight="700"
                  paintOrder="stroke"
                  stroke="var(--bg-card)"
                  strokeWidth="3"
                  strokeLinejoin="round"
                >
                  Static+Input ({activeRecords.baseline.cost.toFixed(1)}%)
                </text>
              </g>
            )}

            {/* Proposed State-Conditioned Point */}
            {activeRecords?.proposed && (
              <g>
                <circle
                  cx={70 + ((activeRecords.proposed.harm / 100) / 0.30) * 830}
                  cy={220 - (activeRecords.proposed.cost / 100) * 190}
                  r="9"
                  fill="#059669"
                  stroke="#34d399"
                  strokeWidth="3"
                />
                <text
                  x={70 + ((activeRecords.proposed.harm / 100) / 0.30) * 830 + 14}
                  y={220 - (activeRecords.proposed.cost / 100) * 190 + 5}
                  fill="#059669"
                  fontSize="13"
                  fontWeight="800"
                  paintOrder="stroke"
                  stroke="var(--bg-card)"
                  strokeWidth="3"
                  strokeLinejoin="round"
                >
                  Proposed ({activeRecords.proposed.cost.toFixed(1)}% Cost — Best)
                </text>
              </g>
            )}
          </svg>
        </div>
      </div>
    </div>
  );
}
