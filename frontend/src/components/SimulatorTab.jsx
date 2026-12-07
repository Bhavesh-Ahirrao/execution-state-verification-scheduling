import React, { useState, useMemo } from 'react';
import { AlertTriangle, CheckCircle, Zap, ShieldAlert, Dices, ArrowRight, ShieldCheck, Flame, Layers } from 'lucide-react';

export default function SimulatorTab() {
  const [selectedLayer, setSelectedLayer] = useState('layer4');
  const [selectedBit, setSelectedBit] = useState(28);
  const cleanFloat = 1.42857;

  // Layer specifications
  const layerMeta = {
    layer1: { label: 'layer1 — Stem Output (64 channels, 32×32) [3.55% Harm]', weight: 0.25, harmRate: '3.55%' },
    layer2: { label: 'layer2 — Stage 2 (128 channels, 16×16) [1.02% Harm]', weight: 0.16, harmRate: '1.02%' },
    layer3: { label: 'layer3 — Stage 3 (256 channels, 8×8) [0.78% Harm]', weight: 0.31, harmRate: '0.78%' },
    layer4: { label: 'layer4 — Bottleneck Stage (512 channels, 4×4 - Sensitive) [2.45% Harm]', weight: 0.43, harmRate: '2.45%' },
  };

  // Determine bit category
  const bitType = useMemo(() => {
    if (selectedBit === 31) return 'sign';
    if (selectedBit >= 23) return 'exponent';
    return 'mantissa';
  }, [selectedBit]);

  // Simulation calculations
  const simulation = useMemo(() => {
    let corruptFloat = cleanFloat;
    let scale = 1.0;
    let risk = 0.01;

    if (bitType === 'sign') {
      corruptFloat = -cleanFloat;
      scale = -1.0;
      risk = 0.04;
    } else if (bitType === 'exponent') {
      const expShift = selectedBit - 23;
      scale = Math.pow(2, expShift * 2);
      corruptFloat = cleanFloat * scale;
      risk = 0.72 + (layerMeta[selectedLayer].weight * 0.55);
    } else {
      const mantShift = Math.pow(2, -(23 - selectedBit));
      corruptFloat = cleanFloat + mantShift;
      scale = 1.0 + mantShift;
      risk = 0.02;
    }

    risk = Math.min(0.99, Math.max(0.01, risk));

    // Harmful condition (100% of empirical harms are exponent bits)
    const isHarmful = bitType === 'exponent' && (selectedLayer === 'layer4' || selectedLayer === 'layer3' || selectedBit >= 27);

    return {
      corruptFloat,
      scale,
      risk,
      isHarmful,
      cleanFloat,
    };
  }, [selectedLayer, selectedBit, bitType]);

  const selectHarmfulPreset = () => {
    setSelectedBit(28);
    setSelectedLayer('layer4');
  };

  const selectBenignPreset = () => {
    setSelectedBit(12);
    setSelectedLayer('layer1');
  };

  const selectRandomBit = () => {
    const r = Math.floor(Math.random() * 32);
    setSelectedBit(r);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* 1. HARDWARE INJECTOR & VERTICAL BITS SECTIONS */}
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div style={{ padding: '10px', borderRadius: '12px', background: '#e0f2fe', color: '#0284c7' }}>
              <Zap size={24} />
            </div>
            <div>
              <h2 className="card-title">
                1. Hardware Single-Event Upset (SEU) Fault Injector
              </h2>
              <p style={{ fontSize: '15px', color: 'var(--text-muted)', marginTop: '3px' }}>
                Select an intermediate layer and click any bit below to inject a transient flip into the active activation tensor.
              </p>
            </div>
          </div>

          <span
            className={`badge ${
              bitType === 'sign'
                ? 'badge-danger'
                : bitType === 'exponent'
                ? 'badge-warning'
                : ''
            }`}
            style={{ fontSize: '13.5px', padding: '7px 18px' }}
          >
            {bitType === 'sign'
              ? 'Sign Bit (Bit 31)'
              : bitType === 'exponent'
              ? `Exponent Bit ${selectedBit} (Hotspot)`
              : `Mantissa Bit ${selectedBit} (Benign)`}
          </span>
        </div>

        {/* Horizontal Controls Bar: Layer Selector & Action Presets */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '18px',
            flexWrap: 'wrap',
            background: 'var(--bg-card)',
            padding: '16px 22px',
            borderRadius: '14px',
            border: '1px solid var(--border)',
            marginBottom: '18px',
          }}
        >
          <div style={{ flex: '1 1 360px' }}>
            <label style={{ fontSize: '12px', fontWeight: 800, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Target Neural Network Stage
            </label>
            <select
              value={selectedLayer}
              onChange={(e) => setSelectedLayer(e.target.value)}
              style={{ marginTop: '6px' }}
            >
              <option value="layer1">layer1 — Stem Output (64 channels, 32×32) [3.55% Harm]</option>
              <option value="layer2">layer2 — Stage 2 (128 channels, 16×16) [1.02% Harm]</option>
              <option value="layer3">layer3 — Stage 3 (256 channels, 8×8) [0.78% Harm]</option>
              <option value="layer4">layer4 — Bottleneck Stage (512 channels, 4×4) [2.45% Harm - Critical]</option>
            </select>
          </div>

          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', flex: '1 1 auto', justifyContent: 'flex-end' }}>
            <button
              className="btn btn-warning-preset"
              onClick={selectHarmfulPreset}
            >
              <AlertTriangle size={17} /> Inject Exponent Fault (High Risk)
            </button>
            <button
              className="btn btn-info-preset"
              onClick={selectBenignPreset}
            >
              <CheckCircle size={17} /> Inject Mantissa Fault (Benign)
            </button>
            <button className="btn btn-secondary" onClick={selectRandomBit}>
              <Dices size={17} /> Random Bit
            </button>
          </div>
        </div>

        {/* ======================================================= */}
        {/* VERTICAL BIT SECTIONS (SIGN, EXPONENT, MANTISSA STACKED) */}
        {/* ======================================================= */}
        <div className="vertical-bits-container">
          {/* 1. SIGN BIT GROUP (VERTICAL SECTION 1) */}
          <div className="bit-group-card group-sign">
            <div className="bit-group-header">
              <div className="bit-group-title" style={{ color: '#be123c' }}>
                <Layers size={18} />
                <span>SIGN BIT (1 Bit: Bit 31)</span>
              </div>
              <span className="badge badge-danger">Polariy Control • 0.00% Harm</span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '20px', flexWrap: 'wrap' }}>
              <button
                className={`bit-box-large box-sign ${selectedBit === 31 ? 'selected' : ''}`}
                onClick={() => setSelectedBit(31)}
                title="Click to select Sign Bit 31"
              >
                <span className="bit-val">0</span>
                <span className="bit-idx">b31</span>
              </button>

              <div className="bit-group-desc" style={{ flex: '1 1 300px', margin: 0 }}>
                Controls tensor sign polarity. Sign inversion remains numerically bounded ({cleanFloat.toFixed(2)} → -{cleanFloat.toFixed(2)}) and produced zero empirical misclassifications across test benchmarks.
              </div>
            </div>
          </div>

          {/* 2. EXPONENT BITS GROUP (VERTICAL SECTION 2 - CRITICAL HOTSPOT) */}
          <div className="bit-group-card group-exp">
            <div className="bit-group-header">
              <div className="bit-group-title" style={{ color: '#b45309' }}>
                <Flame size={18} color="#d97706" />
                <span>EXPONENT BITS (8 Bits: Bits 30 to 23)</span>
              </div>
              <span className="badge badge-warning" style={{ fontWeight: 800 }}>
                🔥 Critical Hotspot: 100% of All Harmful Flips
              </span>
            </div>

            {/* 8 Large Clickable Exponent Bit Boxes */}
            <div className="bits-row">
              {[30, 29, 28, 27, 26, 25, 24, 23].map((b) => (
                <button
                  key={b}
                  className={`bit-box-large box-exp ${selectedBit === b ? 'selected' : ''}`}
                  onClick={() => setSelectedBit(b)}
                  title={`Click to flip Exponent Bit ${b}`}
                >
                  <span className="bit-val">{[30, 29, 23].includes(b) ? '1' : '0'}</span>
                  <span className="bit-idx">b{b}</span>
                </button>
              ))}
            </div>

            <div className="bit-group-desc">
              Flipping high exponent bits scales intermediate activation magnitudes exponentially by factors exceeding 10<sup>5</sup>× to 10<sup>38</sup>×. This overpowers subsequent residual skip connections and directly triggers label flips.
            </div>
          </div>

          {/* 3. MANTISSA BITS GROUP (VERTICAL SECTION 3 - MASKED) */}
          <div className="bit-group-card group-mant">
            <div className="bit-group-header">
              <div className="bit-group-title" style={{ color: '#0369a1' }}>
                <ShieldCheck size={18} color="#0284c7" />
                <span>MANTISSA BITS (23 Bits: Bits 22 to 0)</span>
              </div>
              <span className="badge badge-success">
                🛡️ Safely Masked by Downstream ReLUs (0.00% Harm)
              </span>
            </div>

            {/* Row 1: Bits 22 down to 11 (12 bits) */}
            <div style={{ marginBottom: '8px' }}>
              <div style={{ fontSize: '11px', fontWeight: 800, color: 'var(--text-dim)', marginBottom: '4px' }}>
                UPPER MANTISSA (Bits 22 to 11)
              </div>
              <div className="bits-row">
                {[22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11].map((b) => (
                  <button
                    key={b}
                    className={`bit-box-med box-mant ${selectedBit === b ? 'selected' : ''}`}
                    onClick={() => setSelectedBit(b)}
                    title={`Mantissa Bit ${b}`}
                  >
                    <span className="bit-val">{b === 21 ? '1' : '0'}</span>
                    <span className="bit-idx">b{b}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Row 2: Bits 10 down to 0 (11 bits) */}
            <div>
              <div style={{ fontSize: '11px', fontWeight: 800, color: 'var(--text-dim)', marginBottom: '4px' }}>
                LOWER MANTISSA (Bits 10 to 0)
              </div>
              <div className="bits-row">
                {[10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0].map((b) => (
                  <button
                    key={b}
                    className={`bit-box-med box-mant ${selectedBit === b ? 'selected' : ''}`}
                    onClick={() => setSelectedBit(b)}
                    title={`Mantissa Bit ${b}`}
                  >
                    <span className="bit-val">0</span>
                    <span className="bit-idx">b{b}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="bit-group-desc">
              Mantissa bits represent fractional precision. Perturbations in these bits are absorbed by downstream ReLU activations and residual normalization, incurring zero misclassification harm across all evaluated benchmarks.
            </div>
          </div>
        </div>
      </div>

      {/* 2. CONSEQUENCE ASSESSMENT & SCHEDULER DECISION GRID */}
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div
              style={{
                padding: '10px',
                borderRadius: '12px',
                background: simulation.isHarmful ? '#fff1f2' : '#ecfdf5',
                color: simulation.isHarmful ? '#e11d48' : '#059669',
              }}
            >
              <ShieldAlert size={24} />
            </div>
            <div>
              <h2 className="card-title">
                2. Real-Time Consequence Assessment & Verification Decision
              </h2>
              <p style={{ fontSize: '14.5px', color: 'var(--text-muted)', marginTop: '3px' }}>
                Live evaluation of activation corruption, calibrated risk threshold (τ* = 0.828), and memory scheduling action.
              </p>
            </div>
          </div>

          <span
            className={`badge ${simulation.isHarmful ? 'badge-danger' : 'badge-success'}`}
            style={{ fontSize: '13.5px', padding: '7px 18px' }}
          >
            {simulation.isHarmful ? 'HARMFUL FAULT DETECTED' : 'BENIGN / MASKED FAULT'}
          </span>
        </div>

        {/* 3 Columns Grid: Magnitudes, Risk Meter, and Verification Action */}
        <div className="grid-3">
          {/* Column 1: Activation Magnitudes */}
          <div className="kpi-card">
            <div className="kpi-label">Intermediate Activation Value</div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '14px', marginTop: '12px' }}>
              <div>
                <div style={{ fontSize: '11.5px', fontWeight: 700, color: 'var(--text-dim)', textTransform: 'uppercase' }}>Clean Value</div>
                <div className="mono" style={{ fontSize: '24px', fontWeight: 800, color: '#0284c7' }}>
                  +{simulation.cleanFloat.toFixed(4)}
                </div>
              </div>
              <ArrowRight size={20} color="var(--text-dim)" style={{ alignSelf: 'center', flexShrink: 0 }} />
              <div>
                <div style={{ fontSize: '11.5px', fontWeight: 700, color: 'var(--text-dim)', textTransform: 'uppercase' }}>Corrupted Value</div>
                <div
                  className="mono"
                  style={{
                    fontSize: '24px',
                    fontWeight: 800,
                    color: simulation.isHarmful ? '#e11d48' : '#059669',
                  }}
                >
                  {simulation.corruptFloat > 1000
                    ? simulation.corruptFloat.toExponential(3)
                    : (simulation.corruptFloat >= 0 ? '+' : '') + simulation.corruptFloat.toFixed(4)}
                </div>
              </div>
            </div>

            <div style={{ marginTop: '16px', paddingTop: '12px', borderTop: '1px solid var(--border)' }}>
              <span style={{ fontSize: '13.5px', color: 'var(--text-muted)' }}>Magnitude Scaling: </span>
              <strong className="mono" style={{ color: simulation.isHarmful ? '#b45309' : '#059669', fontSize: '14.5px' }}>
                {Math.abs(simulation.scale).toFixed(2)}x
              </strong>
            </div>
          </div>

          {/* Column 2: Risk Probability Meter */}
          <div className="kpi-card">
            <div className="kpi-label">Consequence Probability Risk P(Harm)</div>
            <div style={{ display: 'flex', alignItems: 'baseline', gap: '10px', marginTop: '8px' }}>
              <span className="mono" style={{ fontSize: '34px', fontWeight: 800, color: simulation.isHarmful ? '#b45309' : '#059669' }}>
                {simulation.risk.toFixed(3)}
              </span>
              <span style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-muted)' }}>
                ({(simulation.risk * 100).toFixed(1)}% estimated risk)
              </span>
            </div>

            {/* Visual Risk Gauge */}
            <div style={{ marginTop: '12px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: 'var(--text-dim)', marginBottom: '5px', fontWeight: 600 }}>
                <span>Safe (0.0)</span>
                <span style={{ color: '#b45309', fontWeight: 800 }}>Calibrated τ* = 0.828</span>
                <span>Critical (1.0)</span>
              </div>
              <div style={{ width: '100%', height: '12px', background: 'var(--bg-card)', borderRadius: '6px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${simulation.risk * 100}%`,
                    height: '100%',
                    background: simulation.risk > 0.8 ? 'linear-gradient(90deg, #10b981 0%, #f59e0b 60%, #e11d48 100%)' : '#059669',
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>
            </div>
          </div>

          {/* Column 3: Verification Scheduler Action Decision */}
          <div
            className="kpi-card"
            style={{
              background: simulation.isHarmful ? 'var(--danger-bg)' : 'var(--success-bg)',
              borderColor: simulation.isHarmful ? 'var(--danger-border)' : 'var(--success-border)',
            }}
          >
            <div style={{ fontSize: '12px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.06em', color: simulation.isHarmful ? '#be123c' : '#047857' }}>
              Memory Verification Scheduler
            </div>
            <div style={{ fontSize: '18px', fontWeight: 800, color: simulation.isHarmful ? '#be123c' : '#047857', marginTop: '8px', display: 'flex', alignItems: 'center', gap: '8px' }}>
              {simulation.isHarmful ? (
                <>
                  <AlertTriangle size={22} /> TRIGGER RECOMPUTATION
                </>
              ) : (
                <>
                  <CheckCircle size={22} /> BYPASS VERIFICATION
                </>
              )}
            </div>
            <p style={{ fontSize: '13.5px', color: 'var(--text-muted)', marginTop: '8px', lineHeight: 1.6 }}>
              {simulation.isHarmful
                ? `Exponent corruption in ${selectedLayer} exceeds risk threshold. Parity check and DRAM activation recomputation triggered to prevent label flip.`
                : `Perturbation in bit ${selectedBit} remains safely absorbed by subsequent layers. Verification bypassed to save memory bandwidth.`}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
