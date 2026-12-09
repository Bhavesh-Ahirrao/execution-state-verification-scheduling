import React, { useState, useEffect } from 'react';
import LandingPage from './components/LandingPage';
import Sidebar from './components/Sidebar';
import SimulatorTab from './components/SimulatorTab';
import ParetoTab from './components/ParetoTab';
import BenchmarksTab from './components/BenchmarksTab';
import V2EvidenceTab from './components/V2EvidenceTab';
import CalculatorTab from './components/CalculatorTab';
import { benchmarkDatasets } from './data/benchmarkData';
import { ShieldCheck, Cpu, ArrowLeft } from 'lucide-react';

export default function App() {
  const [currentView, setCurrentView] = useState('landing'); // 'landing' | 'dashboard'
  const [activeTab, setActiveTab] = useState('simulator');
  const [selectedDataset, setSelectedDataset] = useState('2000');
  const [theme, setTheme] = useState('light');
  const [isFullscreen, setIsFullscreen] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(!!document.fullscreenElement);
    };
    document.addEventListener('fullscreenchange', handleFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange);
  }, []);

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      if (document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      }
    }
  };

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  };

  const handleEnterDashboard = (tab = 'simulator') => {
    setActiveTab(tab);
    setCurrentView('dashboard');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const currentDataset = benchmarkDatasets[selectedDataset];

  const getPageTitle = (tab) => {
    switch (tab) {
      case 'simulator': return 'Hardware SEU Fault Simulator';
      case 'pareto': return 'Policy & Budget Scheduler';
      case 'benchmarks': return 'Empirical Benchmarks';
      case 'v2': return 'Version 2 Evidence';
      case 'calculator': return 'Edge Savings Calculator';
      default: return 'Dashboard';
    }
  };

  // 1. STANDALONE FIRST PAGE: LANDING PAGE
  if (currentView === 'landing') {
    return (
      <LandingPage
        onEnterDashboard={handleEnterDashboard}
        dataset={currentDataset}
        theme={theme}
        toggleTheme={toggleTheme}
        isFullscreen={isFullscreen}
        toggleFullscreen={toggleFullscreen}
        selectedDataset={selectedDataset}
        setSelectedDataset={setSelectedDataset}
      />
    );
  }

  // 2. SECOND PAGE: FULL WORKSPACE DASHBOARD (VERTICAL SIDEBAR + MODULES)
  return (
    <div className="dashboard-app-layout">
      {/* Vertical Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onGoToLanding={() => setCurrentView('landing')}
        selectedDataset={selectedDataset}
        setSelectedDataset={setSelectedDataset}
        datasets={benchmarkDatasets}
        theme={theme}
        toggleTheme={toggleTheme}
        isFullscreen={isFullscreen}
        toggleFullscreen={toggleFullscreen}
      />

      {/* Main Content Viewport */}
      <div className="main-viewport">
        {/* Sticky Topbar */}
        <header className="viewport-topbar">
          <div className="viewport-breadcrumb">
            <button 
              className="breadcrumb-home-link"
              onClick={() => setCurrentView('landing')}
              title="Return to Landing Page"
            >
              <ArrowLeft size={15} />
              <span>Back to Landing Page</span>
            </button>
            <span style={{ color: 'var(--text-dim)', opacity: 0.5, fontWeight: 300, fontSize: '16px' }}>/</span>
            <span style={{ fontWeight: 800, color: 'var(--text-main)', fontSize: '16px', letterSpacing: '-0.01em' }}>
              {getPageTitle(activeTab)}
            </span>
          </div>

          {activeTab !== 'v2' && <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
            <span className="badge badge-success" style={{ fontSize: '11px', padding: '4px 10px' }}>
              <ShieldCheck size={13} /> CIFAR-10 ({currentDataset.cleanAccuracy}% Acc)
            </span>
            <span className="badge" style={{ fontSize: '11px', padding: '4px 10px', background: '#f5f3ff', color: '#6d28d9', borderColor: '#ddd6fe' }}>
              <Cpu size={13} /> ResNet-18 FP32
            </span>
          </div>}
        </header>

        {/* Dynamic Dashboard Views */}
        <main className="content-container">
          {activeTab === 'simulator' && <SimulatorTab />}
          {activeTab === 'pareto' && <ParetoTab dataset={currentDataset} />}
          {activeTab === 'benchmarks' && <BenchmarksTab dataset={currentDataset} />}
          {activeTab === 'v2' && <V2EvidenceTab />}
          {activeTab === 'calculator' && <CalculatorTab />}
        </main>

        {/* Viewport Footer */}
        <footer className="viewport-footer">
          <div>
            Execution-State-Conditioned Verification Scheduling • Neural Network Memory Reliability Research
          </div>
          {activeTab !== 'v2' && <div style={{ display: 'flex', gap: '16px' }}>
            <span>Dataset: {currentDataset.label}</span>
            <span>Clean Acc: 94.60% (CIFAR-10)</span>
            <span>Validated on NVIDIA RTX 3050 GPU</span>
          </div>}
        </footer>
      </div>
    </div>
  );
}
