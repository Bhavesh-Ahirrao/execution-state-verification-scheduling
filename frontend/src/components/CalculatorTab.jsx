import React, { useState, useMemo } from 'react';
import { Cpu, Zap, BatteryCharging, ArrowDownCircle, Gauge, Plus, Minus } from 'lucide-react';

export default function CalculatorTab() {
  const [queries, setQueries] = useState(1000000);
  const [flopsPerCheck, setFlopsPerCheck] = useState(11000000);
  const [energyPerCheck, setEnergyPerCheck] = useState(4.5); // microjoules

  const baselineOverhead = 0.7167; // 71.67%
  const proposedOverhead = 0.6167; // 61.67%

  const calculations = useMemo(() => {
    const baselineChecks = queries * baselineOverhead;
    const proposedChecks = queries * proposedOverhead;
    const checksSaved = baselineChecks - proposedChecks;

    const teraFlopsSaved = (checksSaved * flopsPerCheck) / 1e12;
    const energyJoulesSaved = (checksSaved * energyPerCheck) / 1e6;
    const relativeSavingsPct = ((baselineOverhead - proposedOverhead) / baselineOverhead) * 100;

    return {
      baselineChecks,
      proposedChecks,
      checksSaved,
      teraFlopsSaved,
      energyJoulesSaved,
      relativeSavingsPct,
    };
  }, [queries, flopsPerCheck, energyPerCheck]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
      {/* Configuration Card */}
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{ padding: '8px', borderRadius: '10px', background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8' }}>
              <Gauge size={22} />
            </div>
            <div>
              <h2 className="card-title" style={{ fontSize: '20px' }}>
                Edge Device Deployment Parameters
              </h2>
              <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Simulate DRAM verification energy and recomputation cycles saved across edge vision accelerators.
              </p>
            </div>
          </div>

          <span className="badge" style={{ fontSize: '13px', padding: '6px 16px' }}>
            Hardware Economics
          </span>
        </div>

        {/* Horizontal Inputs Bar with Visible Stepper +/- Buttons */}
        <div className="grid-3" style={{ background: 'var(--bg-card)', padding: '20px 22px', borderRadius: '14px', border: '1px solid var(--border)' }}>
          {/* Parameter 1: Queries */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <label style={{ fontSize: '12px', fontWeight: 800, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Daily Inferences
              </label>
              <span className="badge" style={{ fontSize: '11px', padding: '2px 8px' }}>
                {(queries / 1e6).toFixed(2)}M / day
              </span>
            </div>
            
            <div className="stepper-box">
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setQueries(q => Math.max(100000, q - 250000))}
                title="Decrease by 250,000 queries"
              >
                <Minus size={18} />
              </button>
              <input
                type="number"
                className="stepper-input mono"
                value={queries}
                onChange={(e) => setQueries(Math.max(1000, Number(e.target.value)))}
                step="250000"
              />
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setQueries(q => q + 250000)}
                title="Increase by 250,000 queries"
              >
                <Plus size={18} />
              </button>
            </div>

            <div className="stepper-quick-presets">
              <button type="button" className="stepper-preset-btn" onClick={() => setQueries(500000)}>500K</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setQueries(1000000)}>1M (Default)</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setQueries(2500000)}>2.5M</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setQueries(5000000)}>5M</button>
            </div>
          </div>

          {/* Parameter 2: FLOPs per check */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <label style={{ fontSize: '12px', fontWeight: 800, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                FLOPs / Recomputation
              </label>
              <span className="badge" style={{ fontSize: '11px', padding: '2px 8px' }}>
                {(flopsPerCheck / 1e6).toFixed(1)} MFLOPs
              </span>
            </div>

            <div className="stepper-box">
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setFlopsPerCheck(f => Math.max(1000000, f - 1000000))}
                title="Decrease by 1,000,000 FLOPs"
              >
                <Minus size={18} />
              </button>
              <input
                type="number"
                className="stepper-input mono"
                value={flopsPerCheck}
                onChange={(e) => setFlopsPerCheck(Math.max(1000, Number(e.target.value)))}
                step="1000000"
              />
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setFlopsPerCheck(f => f + 1000000)}
                title="Increase by 1,000,000 FLOPs"
              >
                <Plus size={18} />
              </button>
            </div>

            <div className="stepper-quick-presets">
              <button type="button" className="stepper-preset-btn" onClick={() => setFlopsPerCheck(5000000)}>5M</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setFlopsPerCheck(11000000)}>11M (ResNet)</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setFlopsPerCheck(25000000)}>25M</button>
            </div>
          </div>

          {/* Parameter 3: Energy */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <label style={{ fontSize: '12px', fontWeight: 800, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Parity Check Energy (µJ)
              </label>
              <span className="badge" style={{ fontSize: '11px', padding: '2px 8px' }}>
                {energyPerCheck.toFixed(1)} µJ/check
              </span>
            </div>

            <div className="stepper-box">
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setEnergyPerCheck(e => Math.max(0.5, Number((e - 0.5).toFixed(1))))}
                title="Decrease by 0.5 µJ"
              >
                <Minus size={18} />
              </button>
              <input
                type="number"
                className="stepper-input mono"
                value={energyPerCheck}
                onChange={(e) => setEnergyPerCheck(Math.max(0.1, Number(e.target.value)))}
                step="0.5"
              />
              <button 
                type="button"
                className="stepper-btn"
                onClick={() => setEnergyPerCheck(e => Number((e + 0.5).toFixed(1)))}
                title="Increase by 0.5 µJ"
              >
                <Plus size={18} />
              </button>
            </div>

            <div className="stepper-quick-presets">
              <button type="button" className="stepper-preset-btn" onClick={() => setEnergyPerCheck(2.0)}>2.0 µJ (L2/L3)</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setEnergyPerCheck(4.5)}>4.5 µJ (Standard)</button>
              <button type="button" className="stepper-preset-btn" onClick={() => setEnergyPerCheck(8.0)}>8.0 µJ (DRAM)</button>
            </div>
          </div>
        </div>
      </div>

      {/* KPI Comparison Grid */}
      <div className="grid-3">
        {/* Full DMR */}
        <div className="kpi-card" style={{ borderTop: '4px solid #64748b' }}>
          <div className="kpi-label">Full Dual Redundancy (DMR)</div>
          <div className="kpi-value">100.0%</div>
          <div className="kpi-sub">{queries.toLocaleString()} Recomputations / Day</div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-dim)' }}>
            Baseline standard in mission-critical avionics (2x compute overhead).
          </div>
        </div>

        {/* Static + Input Baseline */}
        <div className="kpi-card" style={{ borderTop: '4px solid #4f46e5' }}>
          <div className="kpi-label">Static + Input Baseline</div>
          <div className="kpi-value" style={{ color: '#4f46e5' }}>{(baselineOverhead * 100).toFixed(1)}%</div>
          <div className="kpi-sub">
            {Math.round(calculations.baselineChecks).toLocaleString()} Recomputations / Day
          </div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--text-dim)' }}>
            Static depth priority plus prediction margin checking.
          </div>
        </div>

        {/* Proposed Scheduling */}
        <div
          className="kpi-card"
          style={{
            borderTop: '4px solid #10b981',
            background: 'var(--success-bg)',
            borderColor: 'var(--success-border)',
          }}
        >
          <div className="kpi-label" style={{ color: 'var(--success)' }}>Proposed Policy Overhead</div>
          <div className="kpi-value" style={{ color: 'var(--success)' }}>
            {(proposedOverhead * 100).toFixed(1)}%
          </div>
          <div className="kpi-sub" style={{ color: 'var(--success)', fontWeight: 700 }}>
            {Math.round(calculations.proposedChecks).toLocaleString()} Recomputations / Day
          </div>
          <div style={{ marginTop: '12px', fontSize: '12.5px', color: 'var(--success)', fontWeight: 600 }}>
            Saves {Math.round(calculations.checksSaved).toLocaleString()} redundant checks daily!
          </div>
        </div>
      </div>

      {/* Aggregate Savings Summary */}
      <div className="grid-2">
        <div className="card" style={{ borderLeft: '5px solid #059669' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
            <div style={{ padding: '14px', borderRadius: '12px', background: 'var(--success-bg)', color: 'var(--success)' }}>
              <Cpu size={28} />
            </div>
            <div>
              <div style={{ fontSize: '12.5px', textTransform: 'uppercase', color: 'var(--text-dim)', fontWeight: 800, letterSpacing: '0.05em' }}>
                Compute Cycles Saved Daily
              </div>
              <div className="mono" style={{ fontSize: '30px', fontWeight: 800, color: 'var(--success)', marginTop: '4px', letterSpacing: '-0.02em' }}>
                {calculations.teraFlopsSaved.toFixed(2)} TeraFLOPs / Day
              </div>
              <div style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
                Equivalent to skipping <strong>{Math.round(calculations.checksSaved).toLocaleString()}</strong> layer recomputations.
              </div>
            </div>
          </div>
        </div>

        <div className="card" style={{ borderLeft: '5px solid #0284c7' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
            <div style={{ padding: '14px', borderRadius: '12px', background: '#e0f2fe', color: '#0284c7' }}>
              <BatteryCharging size={28} />
            </div>
            <div>
              <div style={{ fontSize: '12.5px', textTransform: 'uppercase', color: 'var(--text-dim)', fontWeight: 800, letterSpacing: '0.05em' }}>
                DRAM Verification Energy Conserved
              </div>
              <div className="mono" style={{ fontSize: '30px', fontWeight: 800, color: '#0284c7', marginTop: '4px', letterSpacing: '-0.02em' }}>
                {calculations.energyJoulesSaved.toFixed(3)} Joules / Day
              </div>
              <div style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
                <strong>{calculations.relativeSavingsPct.toFixed(2)}%</strong> relative reduction in verification overhead.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
