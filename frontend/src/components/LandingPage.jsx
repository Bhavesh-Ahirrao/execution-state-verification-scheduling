import React from 'react';
import { 
  Zap, 
  TrendingDown, 
  BarChart3, 
  Cpu, 
  ShieldCheck, 
  Layers, 
  ArrowRight, 
  Activity, 
  CheckCircle2, 
  Sparkles,
  Gauge,
  Sun,
  Moon,
  Maximize2,
  Minimize2,
  Sliders,
  Award,
  LayoutDashboard
} from 'lucide-react';

export default function LandingPage({ 
  onEnterDashboard, 
  dataset, 
  theme, 
  toggleTheme, 
  isFullscreen, 
  toggleFullscreen,
  selectedDataset,
  setSelectedDataset
}) {
  return (
    <div className="landing-page-root">
      {/* 1. STANDALONE TOP NAVIGATION NAVBAR */}
      <header className="landing-navbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexShrink: 0 }}>
          <div className="brand-icon-box" style={{ width: '40px', height: '40px' }}>
            <Layers size={20} color="#ffffff" />
          </div>
          <div>
            <div style={{ fontSize: '18px', fontWeight: 800, color: 'var(--text-main)', letterSpacing: '-0.02em' }}>
              MemoryGuard AI
            </div>
            <div style={{ fontSize: '11px', color: 'var(--text-dim)', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Execution-State Verification
            </div>
          </div>
        </div>

        {/* Navbar Center Badges */}
        <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap', justifyContent: 'center' }}>
          <span className="badge badge-success">
            <ShieldCheck size={14} /> ResNet-18 ({dataset.cleanAccuracy}% CIFAR-10)
          </span>
          <span className="badge" style={{ background: '#f5f3ff', color: '#6d28d9', borderColor: '#ddd6fe' }}>
            <Cpu size={14} /> IEEE 754 Fault Tolerance
          </span>
        </div>

        {/* Navbar Right Actions */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexShrink: 0 }}>
          {/* Dataset Switcher */}
          <div className="dataset-toggle">
            <button
              className={`dataset-btn ${selectedDataset === '2000' ? 'active' : ''}`}
              onClick={() => setSelectedDataset('2000')}
            >
              2K Injections
            </button>
            <button
              className={`dataset-btn ${selectedDataset === '4000' ? 'active' : ''}`}
              onClick={() => setSelectedDataset('4000')}
            >
              4K Multi-Seed
            </button>
          </div>

          <button
            className="icon-action-btn"
            onClick={toggleTheme}
            title={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
          >
            {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          </button>

          <button
            className="icon-action-btn"
            onClick={toggleFullscreen}
            title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
          >
            {isFullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
          </button>

          {/* Primary CTA */}
          <button 
            className="btn btn-primary"
            style={{ padding: '10px 22px', fontSize: '14.5px', borderRadius: '10px', fontWeight: 800, whiteSpace: 'nowrap' }}
            onClick={() => onEnterDashboard('simulator')}
          >
            Enter Dashboard <ArrowRight size={16} />
          </button>
        </div>
      </header>

      {/* 2. MAIN LANDING CONTENT CONTAINER */}
      <div className="landing-content-body">
        {/* HERO SECTION */}
        <section 
          className="card"
          style={{
            background: 'linear-gradient(135deg, var(--bg-surface) 0%, rgba(2, 132, 199, 0.05) 50%, rgba(79, 70, 229, 0.04) 100%)',
            borderColor: 'var(--border-bright)',
            padding: '48px 48px',
            position: 'relative',
            overflow: 'hidden',
          }}
        >
          <div style={{ position: 'relative', zIndex: 2, maxWidth: '1080px' }}>
            <div style={{ display: 'flex', gap: '10px', alignItems: 'center', marginBottom: '18px', flexWrap: 'wrap' }}>
              <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', borderColor: '#bae6fd', fontSize: '13px', padding: '6px 14px' }}>
                <Sparkles size={14} /> Next-Gen Deep Learning Memory Reliability
              </span>
            </div>

            <h1 
              style={{ 
                fontSize: '44px', 
                fontWeight: 800, 
                letterSpacing: '-0.025em', 
                lineHeight: 1.2, 
                color: 'var(--text-main)',
                marginBottom: '18px' 
              }}
            >
              Execution-State-Conditioned Memory Verification Scheduling
            </h1>

            <p 
              style={{ 
                fontSize: '18px', 
                color: 'var(--text-muted)', 
                lineHeight: 1.7, 
                marginBottom: '32px',
                maxWidth: '960px'
              }}
            >
              A selective, risk-aware fault tolerance architecture for deep neural networks. By conditioning verification decisions on clean intermediate activation states, our policy detects harmful single-event upsets (SEUs) in DRAM while bypassing benign faults—slashing verification overhead by up to <strong>13.95% relative to baselines</strong> while strictly satisfying mission-critical safety bounds.
            </p>

            {/* Hero Action Button */}
            <div style={{ display: 'flex', alignItems: 'center' }}>
              <button 
                className="btn btn-primary" 
                style={{ 
                  padding: '16px 36px', 
                  fontSize: '17px', 
                  borderRadius: '12px', 
                  fontWeight: 800,
                  boxShadow: '0 6px 20px rgba(2, 132, 199, 0.35)',
                  letterSpacing: '-0.01em'
                }}
                onClick={() => onEnterDashboard('simulator')}
              >
                <LayoutDashboard size={22} /> Enter Dashboard <ArrowRight size={18} />
              </button>
            </div>
          </div>
        </section>

        {/* 3. KEY RESEARCH HIGHLIGHTS (4 KPIS) */}
        <section>
          <div style={{ marginBottom: '16px' }}>
            <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'var(--text-main)' }}>
              Empirical Research Highlights
            </h2>
            <p style={{ fontSize: '15px', color: 'var(--text-muted)' }}>
              Rigorously validated across {dataset.samples} test samples and {dataset.injections.toLocaleString()} fault injections on genuine photographic CIFAR-10 data.
            </p>
          </div>

          <div className="grid-4">
            <div className="kpi-card" style={{ borderTop: '4px solid #10b981', padding: '24px' }}>
              <div className="kpi-label">Clean Baseline Accuracy</div>
              <div className="kpi-value" style={{ color: '#059669', fontSize: '36px' }}>
                {dataset.cleanAccuracy.toFixed(2)}%
              </div>
              <div className="kpi-sub">Genuine photographic CIFAR-10 test set</div>
            </div>

            <div className="kpi-card" style={{ borderTop: '4px solid #0284c7', padding: '24px' }}>
              <div className="kpi-label">Verification Cost Savings</div>
              <div className="kpi-value" style={{ color: '#0284c7', fontSize: '36px' }}>
                10.00%
              </div>
              <div className="kpi-sub">Absolute savings over baseline (61.7% vs 71.7%)</div>
            </div>

            <div className="kpi-card" style={{ borderTop: '4px solid #4f46e5', padding: '24px' }}>
              <div className="kpi-label">Safety Compliance</div>
              <div className="kpi-value" style={{ color: '#4f46e5', fontSize: '36px' }}>
                0 Violations
              </div>
              <div className="kpi-sub">Strictly satisfied at γ ≤ 0.20 via validation calibration</div>
            </div>

            <div className="kpi-card" style={{ borderTop: '4px solid #d97706', padding: '24px' }}>
              <div className="kpi-label">Vulnerability Hotspot</div>
              <div className="kpi-value" style={{ color: '#d97706', fontSize: '36px' }}>
                100% Exponent
              </div>
              <div className="kpi-sub">All harmful flips localized to bits 30 to 23</div>
            </div>
          </div>
        </section>

        {/* 4. ARCHITECTURE PIPELINE WALKTHROUGH */}
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title" style={{ fontSize: '24px' }}>
                <Activity size={24} color="#0284c7" /> How State-Conditioned Verification Works
              </h2>
              <p style={{ fontSize: '15px', color: 'var(--text-muted)', marginTop: '3px' }}>
                End-to-end operational pipeline from clean inference to selective DRAM recomputation.
              </p>
            </div>
          </div>

          <div className="grid-4" style={{ marginTop: '10px' }}>
            <div style={{ background: 'var(--bg-card)', padding: '24px', borderRadius: '14px', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '12px' }}>
                <span style={{ width: '32px', height: '32px', borderRadius: '50%', background: '#e0f2fe', color: '#0284c7', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 800, fontSize: '14px' }}>
                  1
                </span>
                <h3 style={{ fontSize: '16px', fontWeight: 800 }}>Clean Forward Pass</h3>
              </div>
              <p style={{ fontSize: '14px', color: 'var(--text-muted)', lineHeight: 1.65 }}>
                Inference begins on photographic CIFAR-10 images. Activations progress through ResNet-18 stem and convolutional stages.
              </p>
            </div>

            <div style={{ background: 'var(--bg-card)', padding: '24px', borderRadius: '14px', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '12px' }}>
                <span style={{ width: '32px', height: '32px', borderRadius: '50%', background: '#fef3c7', color: '#b45309', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 800, fontSize: '14px' }}>
                  2
                </span>
                <h3 style={{ fontSize: '16px', fontWeight: 800 }}>Transient Bit-Flip</h3>
              </div>
              <p style={{ fontSize: '14px', color: 'var(--text-muted)', lineHeight: 1.65 }}>
                Thermal fluctuations or radiation induce a transient bit flip in DRAM or cache activation registers during inference.
              </p>
            </div>

            <div style={{ background: 'var(--bg-card)', padding: '24px', borderRadius: '14px', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '12px' }}>
                <span style={{ width: '32px', height: '32px', borderRadius: '50%', background: '#f5f3ff', color: '#6d28d9', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 800, fontSize: '14px' }}>
                  3
                </span>
                <h3 style={{ fontSize: '16px', fontWeight: 800 }}>Risk Estimation</h3>
              </div>
              <p style={{ fontSize: '14px', color: 'var(--text-muted)', lineHeight: 1.65 }}>
                Lightweight consequence estimator evaluates clean intermediate activation state norms and logit margins to predict P(Harm).
              </p>
            </div>

            <div style={{ background: 'var(--bg-card)', padding: '24px', borderRadius: '14px', border: '1px solid var(--border)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '12px' }}>
                <span style={{ width: '32px', height: '32px', borderRadius: '50%', background: '#ecfdf5', color: '#059669', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 800, fontSize: '14px' }}>
                  4
                </span>
                <h3 style={{ fontSize: '16px', fontWeight: 800 }}>Selective Verification</h3>
              </div>
              <p style={{ fontSize: '14px', color: 'var(--text-muted)', lineHeight: 1.65 }}>
                If P(Harm) exceeds calibrated threshold τ*, memory recomputation is triggered. Otherwise, benign faults are safely bypassed.
              </p>
            </div>
          </div>
        </section>

        {/* 5. INTERACTIVE FEATURE MODULE CARDS */}
        <section>
          <div style={{ marginBottom: '16px' }}>
            <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'var(--text-main)' }}>
              Interactive Workspace Modules
            </h2>
            <p style={{ fontSize: '15px', color: 'var(--text-muted)' }}>
              Click any module below to open the interactive dashboard and test it live.
            </p>
          </div>

          <div className="grid-3">
            <div 
              className="card interactive-preview-card" 
              onClick={() => onEnterDashboard('simulator')}
            >
              <div style={{ padding: '12px', borderRadius: '14px', background: '#e0f2fe', color: '#0284c7', width: 'fit-content', marginBottom: '16px' }}>
                <Zap size={26} />
              </div>
              <h3 style={{ fontSize: '20px', fontWeight: 800, marginBottom: '8px' }}>
                Hardware Fault Simulator
              </h3>
              <p style={{ fontSize: '15px', color: 'var(--text-muted)', lineHeight: 1.65, marginBottom: '20px' }}>
                Interact with the vertical 32-bit register. Test sign, exponent, and mantissa bit-flips across ResNet-18 layers in real time.
              </p>
              <div style={{ marginTop: 'auto', paddingTop: '14px' }}>
                <button
                  className="btn"
                  style={{
                    width: '100%',
                    background: '#e0f2fe',
                    color: '#0284c7',
                    borderColor: '#bae6fd',
                    fontWeight: 800,
                    fontSize: '14px',
                    padding: '11px 18px',
                    borderRadius: '10px',
                    cursor: 'pointer'
                  }}
                  onClick={(e) => { e.stopPropagation(); onEnterDashboard('simulator'); }}
                >
                  Launch Simulator <ArrowRight size={16} />
                </button>
              </div>
            </div>

            <div 
              className="card interactive-preview-card" 
              onClick={() => onEnterDashboard('pareto')}
            >
              <div style={{ padding: '12px', borderRadius: '14px', background: '#ecfdf5', color: '#059669', width: 'fit-content', marginBottom: '16px' }}>
                <TrendingDown size={26} />
              </div>
              <h3 style={{ fontSize: '20px', fontWeight: 800, marginBottom: '8px' }}>
                Policy & Budget Scheduler
              </h3>
              <p style={{ fontSize: '15px', color: 'var(--text-muted)', lineHeight: 1.65, marginBottom: '20px' }}>
                Explore the empirical Pareto trade-off curve. Adjust the target safety constraint (γ) and compare four verification policies.
              </p>
              <div style={{ marginTop: 'auto', paddingTop: '14px' }}>
                <button
                  className="btn"
                  style={{
                    width: '100%',
                    background: '#ecfdf5',
                    color: '#059669',
                    borderColor: '#a7f3d0',
                    fontWeight: 800,
                    fontSize: '14px',
                    padding: '11px 18px',
                    borderRadius: '10px',
                    cursor: 'pointer'
                  }}
                  onClick={(e) => { e.stopPropagation(); onEnterDashboard('pareto'); }}
                >
                  Explore Policy Scheduler <ArrowRight size={16} />
                </button>
              </div>
            </div>

            <div 
              className="card interactive-preview-card" 
              onClick={() => onEnterDashboard('calculator')}
            >
              <div style={{ padding: '12px', borderRadius: '14px', background: '#f5f3ff', color: '#6d28d9', width: 'fit-content', marginBottom: '16px' }}>
                <Gauge size={26} />
              </div>
              <h3 style={{ fontSize: '20px', fontWeight: 800, marginBottom: '8px' }}>
                Edge Savings Calculator
              </h3>
              <p style={{ fontSize: '15px', color: 'var(--text-muted)', lineHeight: 1.65, marginBottom: '20px' }}>
                Calculate projected TeraFLOPs and DRAM verification microjoules conserved on edge devices compared to full Dual Modular Redundancy.
              </p>
              <div style={{ marginTop: 'auto', paddingTop: '14px' }}>
                <button
                  className="btn"
                  style={{
                    width: '100%',
                    background: '#f5f3ff',
                    color: '#6d28d9',
                    borderColor: '#ddd6fe',
                    fontWeight: 800,
                    fontSize: '14px',
                    padding: '11px 18px',
                    borderRadius: '10px',
                    cursor: 'pointer'
                  }}
                  onClick={(e) => { e.stopPropagation(); onEnterDashboard('calculator'); }}
                >
                  Open Savings Calculator <ArrowRight size={16} />
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* 6. LANDING PAGE FOOTER */}
      <footer className="landing-footer">
        <div>
          Execution-State-Conditioned Verification Scheduling • Neural Network Memory Reliability Research
        </div>
        <div style={{ display: 'flex', gap: '20px' }}>
          <span>Dataset: {dataset.label}</span>
          <span>Clean Acc: 94.60% (CIFAR-10)</span>
          <span>Validated on NVIDIA RTX 3050 GPU</span>
        </div>
      </footer>
    </div>
  );
}
