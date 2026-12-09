import React, { useState, useEffect } from 'react';
import { 
  Home, 
  Activity, 
  TrendingDown, 
  BarChart3, 
  Zap, 
  ShieldCheck, 
  Maximize2, 
  Minimize2, 
  Sun, 
  Moon,
  Layers,
  ArrowLeft
} from 'lucide-react';

export default function Sidebar({ 
  activeTab, 
  setActiveTab, 
  onGoToLanding,
  selectedDataset, 
  setSelectedDataset, 
  datasets,
  theme,
  toggleTheme,
  isFullscreen,
  toggleFullscreen
}) {
  const current = datasets[selectedDataset];

  const navItems = [
    { id: 'simulator', label: 'Fault Simulator', icon: Activity, badge: 'Live SEU' },
    { id: 'pareto', label: 'Policy Scheduler', icon: TrendingDown, badge: 'Budget' },
    { id: 'benchmarks', label: 'Empirical Benchmarks', icon: BarChart3, badge: 'Audited' },
    { id: 'v2', label: 'Version 2 Evidence', icon: BarChart3 },
    { id: 'calculator', label: 'Edge Savings Calculator', icon: Zap, badge: 'Hardware' },
  ];

  return (
    <aside className="vertical-sidebar">
      {/* 1. BRAND LOGO (CLICK TO RETURN HOME) */}
      <div 
        className="sidebar-brand"
        onClick={onGoToLanding}
        title="Click to return to Landing Page"
        style={{ cursor: 'pointer' }}
      >
        <div className="brand-icon-box">
          <Layers size={22} color="#ffffff" />
        </div>
        <div>
          <div className="brand-title">MemoryGuard</div>
          <div className="brand-subtitle">State-Conditioned Verification</div>
        </div>
      </div>

      {/* 2. VERTICAL NAVIGATION LINKS */}
      <nav className="sidebar-nav">
        <div className="sidebar-nav-section-title">Dashboard Modules</div>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              className={`sidebar-nav-item ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                <Icon size={19} />
                <span>{item.label}</span>
              </div>
              {item.badge && (
                <span className={`nav-item-badge ${isActive ? 'active' : ''}`}>
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* 3. SIDEBAR FOOTER (CONTROLS & SETTINGS) */}
      <div className="sidebar-footer">
        {/* Model Spec Card */}
        {activeTab !== 'v2' && <div className="sidebar-model-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', fontWeight: 800, color: '#059669', textTransform: 'uppercase' }}>
            <ShieldCheck size={14} /> ResNet-18 Active
          </div>
          <div style={{ fontSize: '12.5px', color: 'var(--text-muted)', marginTop: '3px' }}>
            CIFAR-10 ({current.cleanAccuracy}% Clean Accuracy)
          </div>
        </div>}

        {/* Dataset Switcher */}
        {activeTab !== 'v2' && <div style={{ marginBottom: '10px' }}>
          <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-dim)', textTransform: 'uppercase', marginBottom: '6px' }}>
            Dataset Scope
          </div>
          <div className="sidebar-dataset-toggle">
            <button
              className={`sidebar-dataset-btn ${selectedDataset === '2000' ? 'active' : ''}`}
              onClick={() => setSelectedDataset('2000')}
            >
              2K Injections
            </button>
            <button
              className={`sidebar-dataset-btn ${selectedDataset === '4000' ? 'active' : ''}`}
              onClick={() => setSelectedDataset('4000')}
            >
              4K Multi-Seed
            </button>
          </div>
        </div>}

        {/* Action Controls: Theme & Fullscreen */}
        <div style={{ display: 'flex', gap: '8px' }}>
          <button
            className="sidebar-ctrl-btn"
            style={{ flex: 1 }}
            onClick={toggleTheme}
            title={theme === 'light' ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
          >
            {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
            <span>{theme === 'light' ? 'Dark' : 'Light'}</span>
          </button>

          <button
            className="sidebar-ctrl-btn"
            style={{ flex: 1 }}
            onClick={toggleFullscreen}
            title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
          >
            {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
            <span>{isFullscreen ? 'Exit' : 'Full'}</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
