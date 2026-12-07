import React from 'react';
import { BarChart2, Layers, CheckCheck, Lightbulb, Shield, Award } from 'lucide-react';

export default function BenchmarksTab({ dataset }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
      {/* 4 Summary Stat Cards */}
      <div className="grid-4">
        <div className="kpi-card" style={{ borderTop: '4px solid #10b981' }}>
          <div className="kpi-label">Clean Baseline Accuracy</div>
          <div className="kpi-value" style={{ color: 'var(--success)' }}>
            {dataset.cleanAccuracy.toFixed(2)}%
          </div>
          <div className="kpi-sub">Genuine Photographic CIFAR-10</div>
        </div>

        <div className="kpi-card" style={{ borderTop: '4px solid #0284c7' }}>
          <div className="kpi-label">Evaluated Fault Injections</div>
          <div className="kpi-value" style={{ color: 'var(--primary)' }}>{dataset.injections.toLocaleString()}</div>
          <div className="kpi-sub">Across {dataset.samples} Test Inferences</div>
        </div>

        <div className="kpi-card" style={{ borderTop: '4px solid #d97706' }}>
          <div className="kpi-label">Exponent Bit Harm Rate</div>
          <div className="kpi-value" style={{ color: 'var(--warning)' }}>
            {dataset.exponentHarmRate.toFixed(2)}%
          </div>
          <div className="kpi-sub">{dataset.exponentShare}% of all harmful flips</div>
        </div>

        <div className="kpi-card" style={{ borderTop: '4px solid #4f46e5' }}>
          <div className="kpi-label">Sign & Mantissa Harm</div>
          <div className="kpi-value" style={{ color: '#4f46e5' }}>
            {dataset.signHarmRate.toFixed(2)}%
          </div>
          <div className="kpi-sub">0 Harmful Faults Measured</div>
        </div>
      </div>

      {/* Grid 2: Nested Estimators & Layer Vulnerability */}
      <div className="grid-2">
        {/* Nested Estimators Table */}
        <div className="card">
          <div className="card-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <div style={{ padding: '8px', borderRadius: '10px', background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8' }}>
                <BarChart2 size={20} />
              </div>
              <div>
                <h3 className="card-title" style={{ fontSize: '18px' }}>
                  Nested Consequence Estimators (EXP_003)
                </h3>
                <p style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                  Hypothesis 1: Incremental predictive value of activation state.
                </p>
              </div>
            </div>
            <span className="badge">Hypothesis 1</span>
          </div>

          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Feature Tier</th>
                  <th>AUROC</th>
                  <th>AUPRC</th>
                  <th>Brier Score</th>
                </tr>
              </thead>
              <tbody>
                {dataset.estimators.map((m, idx) => (
                  <tr
                    key={idx}
                    style={{
                      background: idx === 2 ? 'rgba(56, 189, 248, 0.08)' : 'transparent',
                    }}
                  >
                    <td>
                      <strong style={{ fontSize: '14px' }}>{m.tier}</strong>
                      <div style={{ fontSize: '11.5px', color: 'var(--text-dim)', marginTop: '2px' }}>
                        {m.note}
                      </div>
                    </td>
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--primary)' }}>{m.auroc.toFixed(4)}</td>
                    <td className="mono" style={{ fontWeight: 700, color: '#4f46e5' }}>{m.auprc.toFixed(4)}</td>
                    <td className="mono" style={{ fontWeight: 700, color: 'var(--success)' }}>{m.brier.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Vulnerability by Depth Table */}
        <div className="card">
          <div className="card-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <div style={{ padding: '8px', borderRadius: '10px', background: 'var(--warning-bg)', color: 'var(--warning)' }}>
                <Layers size={20} />
              </div>
              <div>
                <h3 className="card-title" style={{ fontSize: '18px' }}>
                  Vulnerability by Layer Depth (EXP_002)
                </h3>
                <p style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                  Stage susceptibility across ResNet-18 architectural depth.
                </p>
              </div>
            </div>
            <span className="badge">Fault Profiling</span>
          </div>

          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Layer Stage</th>
                  <th>Spatial Dim</th>
                  <th>Channels</th>
                  <th>Harm Rate</th>
                  <th>Events</th>
                </tr>
              </thead>
              <tbody>
                {dataset.layers.map((l, idx) => (
                  <tr
                    key={idx}
                    style={{
                      background: l.name === 'layer4' ? 'rgba(225, 29, 72, 0.06)' : 'transparent',
                    }}
                  >
                    <td>
                      <code className="mono" style={{ color: 'var(--text-main)', fontWeight: 700, fontSize: '13.5px' }}>{l.name}</code>
                      <div style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
                        {l.stage}
                      </div>
                    </td>
                    <td className="mono">{l.dim}</td>
                    <td className="mono">{l.channels}</td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span
                          className="mono"
                          style={{
                            fontWeight: 800,
                            color: l.name === 'layer4' || l.name === 'layer1' ? 'var(--warning)' : 'var(--primary)',
                          }}
                        >
                          {l.harmRate.toFixed(2)}%
                        </span>
                        <div style={{ width: '40px', height: '6px', background: 'var(--border)', borderRadius: '3px', overflow: 'hidden' }}>
                          <div style={{ width: `${(l.harmRate / 4.0) * 100}%`, height: '100%', background: l.name === 'layer4' ? '#e11d48' : '#0284c7' }} />
                        </div>
                      </div>
                    </td>
                    <td className="mono" style={{ color: 'var(--text-muted)', fontSize: '12.5px' }}>{l.count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Scientific Insights Banner */}
      <div
        className="card"
        style={{
          background: 'linear-gradient(135deg, rgba(2, 132, 199, 0.08) 0%, rgba(79, 70, 229, 0.06) 100%)',
          borderColor: 'var(--border-bright)',
        }}
      >
        <div style={{ display: 'flex', gap: '16px', alignItems: 'flex-start' }}>
          <div
            style={{
              padding: '12px',
              borderRadius: '12px',
              background: '#e0f2fe',
              color: '#0284c7',
            }}
          >
            <Lightbulb size={26} />
          </div>
          <div>
            <h3 style={{ fontSize: '18px', fontWeight: 800, color: 'var(--text-main)', marginBottom: '6px' }}>
              Key Scientific Audit Takeaways
            </h3>
            <p style={{ fontSize: '13.5px', color: 'var(--text-muted)', lineHeight: 1.65 }}>
              <strong>1. Baseline Integrity:</strong> Removing future fault bit-index leakage establishes a realistic static AUROC baseline of <strong>0.7897</strong>, eliminating artificial ~0.99 metric saturation.<br />
              <strong>2. Decision Boundary Utility:</strong> Intermediate activation features provide critical value at calibrated threshold boundaries rather than unweighted global AUC ranking.<br />
              <strong>3. Constraint Compliance:</strong> With conservative validation calibration (0.80 × γ), the proposed policy achieves strictly compliant test safety with zero constraint violations.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
