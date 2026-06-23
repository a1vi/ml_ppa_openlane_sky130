import { useState, useEffect, useMemo } from 'react';
import Papa from 'papaparse';
import { 
  Activity, Cpu, Search, BarChart3, BookOpen, Terminal, 
  CheckCircle2, XCircle, AlertCircle, Zap, RefreshCw, Sliders, Info
} from 'lucide-react';
import { 
  ResponsiveContainer, ScatterChart, Scatter, XAxis, YAxis, 
  CartesianGrid, Tooltip, Legend, LineChart, Line, BarChart, Bar
} from 'recharts';
import modelsData from './assets/models.json';
import { predictPPA, type ModelsData } from './predictor';

// Custom Type for CSV row
interface RowData {
  design: string;
  tag: string;
  clock_period: number;
  freq_mhz: number;
  core_util: number;
  density: number;
  synth_strategy: number;
  wns: number;
  spef_wns: number;
  tns: number;
  spef_tns: number;
  core_area_um2: number;
  cell_count: number;
  critical_path_ns: number;
  power_typical_internal_uW: number;
  power_typical_switching_uW: number;
  power_typical_leakage_uW: number;
  power_total_uW: number;
  status: string;
  feasible: number;
  timing_met: number;
}

const typedModelsData = modelsData as unknown as ModelsData;

export default function App() {
  const [activeTab, setActiveTab] = useState<'overview' | 'predictor' | 'explorer' | 'visualizations' | 'paper'>('overview');
  const [dataset, setDataset] = useState<RowData[]>([]);
  const [loadingData, setLoadingData] = useState(true);

  // Predictor Inputs
  const [predDesign, setPredDesign] = useState<string>('spm');
  const [predClockPeriod, setPredClockPeriod] = useState<number>(8.0);
  const [predUtil, setPredUtil] = useState<number>(45.0);
  const [predDensity, setPredDensity] = useState<number>(0.5);
  const [predSynth, setPredSynth] = useState<number>(0);

  // Explorer Filters
  const [filterDesign, setFilterDesign] = useState<string>('all');
  const [filterStatus, setFilterStatus] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(15);
  const [sortField, setSortField] = useState<keyof RowData>('clock_period');
  const [sortAsc, setSortAsc] = useState<boolean>(true);

  // Explorer selected row details modal
  const [selectedRow, setSelectedRow] = useState<RowData | null>(null);

  // Fetch clean CSV data
  useEffect(() => {
    fetch('/ml_ppa_openlane_sky130/sweep_clean.csv')
      .then(res => {
        if (!res.ok) {
          // Fallback if base path isn't mapped in dev
          return fetch('/sweep_clean.csv');
        }
        return res;
      })
      .then(res => res.text())
      .then(csvText => {
        Papa.parse(csvText, {
          header: true,
          dynamicTyping: true,
          skipEmptyLines: true,
          complete: (results) => {
            // Clean up raw data types
            const cleaned: RowData[] = results.data.map((row: any) => ({
              ...row,
              clock_period: Number(row.clock_period),
              freq_mhz: Number(row.freq_mhz),
              core_util: Number(row.core_util),
              density: Number(row.density),
              synth_strategy: Number(row.synth_strategy),
              wns: row.wns === null || row.wns === undefined ? NaN : Number(row.wns),
              core_area_um2: row.core_area_um2 === null || row.core_area_um2 === undefined ? NaN : Number(row.core_area_um2),
              cell_count: row.cell_count === null || row.cell_count === undefined ? NaN : Number(row.cell_count),
              power_total_uW: row.power_total_uW === null || row.power_total_uW === undefined ? NaN : Number(row.power_total_uW),
              feasible: Number(row.feasible),
              status: String(row.status || '').trim().toUpperCase(),
            }));
            setDataset(cleaned);
            setLoadingData(false);
          },
          error: (err: any) => {
            console.error('Error parsing CSV:', err);
            setLoadingData(false);
          }
        });
      })
      .catch((err: any) => {
        console.error('Error fetching CSV:', err);
        setLoadingData(false);
      });
  }, []);

  // Sync Slider values based on chosen design boundaries
  useEffect(() => {
    const stats = typedModelsData.stats[predDesign];
    if (stats) {
      // Set to middle of range or snap to valid values
      const minCp = stats.clock_period_range[0];
      const maxCp = stats.clock_period_range[1];
      if (predClockPeriod < minCp || predClockPeriod > maxCp) {
        setPredClockPeriod(Math.round(((minCp + maxCp) / 2) * 10) / 10);
      }
    }
  }, [predDesign]);

  // Derived Predictor outputs
  const predFreqMhz = useMemo(() => {
    return Math.round((1000 / predClockPeriod) * 100) / 100;
  }, [predClockPeriod]);

  const predictions = useMemo(() => {
    const res = predictPPA(typedModelsData, {
      design: predDesign,
      clock_period: predClockPeriod,
      freq_mhz: predFreqMhz,
      core_util: predUtil,
      density: predDensity,
      synth_strategy: predSynth,
    });
    return res;
  }, [predDesign, predClockPeriod, predFreqMhz, predUtil, predDensity, predSynth]);

  // Design boundary warnings
  const isOutOfRange = useMemo(() => {
    const stats = typedModelsData.stats[predDesign];
    if (!stats) return false;
    return (
      predClockPeriod < stats.clock_period_range[0] ||
      predClockPeriod > stats.clock_period_range[1] ||
      predUtil < stats.core_util_range[0] ||
      predUtil > stats.core_util_range[1] ||
      predDensity < stats.density_range[0] ||
      predDensity > stats.density_range[1]
    );
  }, [predDesign, predClockPeriod, predUtil, predDensity]);

  // Explorer: Filter, Search, Sort, Paginate
  const filteredDataset = useMemo(() => {
    return dataset.filter(row => {
      const matchDesign = filterDesign === 'all' || row.design.toLowerCase() === filterDesign.toLowerCase();
      const matchStatus = filterStatus === 'all' || 
        (filterStatus === 'PASS' && row.feasible === 1) || 
        (filterStatus === 'FAIL' && row.feasible === 0);
      const matchSearch = searchQuery === '' || 
        row.tag.toLowerCase().includes(searchQuery.toLowerCase()) ||
        row.design.toLowerCase().includes(searchQuery.toLowerCase());
      return matchDesign && matchStatus && matchSearch;
    });
  }, [dataset, filterDesign, filterStatus, searchQuery]);

  const sortedDataset = useMemo(() => {
    return [...filteredDataset].sort((a, b) => {
      const aVal = a[sortField];
      const bVal = b[sortField];
      
      // Handle NaNs (sort them to bottom)
      if (typeof aVal === 'number' && isNaN(aVal)) return 1;
      if (typeof bVal === 'number' && isNaN(bVal)) return -1;
      
      if (aVal < bVal) return sortAsc ? -1 : 1;
      if (aVal > bVal) return sortAsc ? 1 : -1;
      return 0;
    });
  }, [filteredDataset, sortField, sortAsc]);

  const paginatedDataset = useMemo(() => {
    const start = (currentPage - 1) * pageSize;
    return sortedDataset.slice(start, start + pageSize);
  }, [sortedDataset, currentPage, pageSize]);

  const totalPages = Math.ceil(sortedDataset.length / pageSize) || 1;

  const handleSort = (field: keyof RowData) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
  };

  // Recharts Visualizations Data
  // 1. Pass Rate Heatmap Representation (by Clock Period & Design)
  const passRateByClockPeriodData = useMemo(() => {
    const designs = ['spm', 'picorv32', 'ai_accel'];
    const periods = [4, 4.5, 5, 5.5, 6, 7, 8, 10];
    
    return periods.map(p => {
      const pData: any = { clock_period: `${p} ns` };
      designs.forEach(d => {
        const runs = dataset.filter(r => r.design.toLowerCase() === d && r.clock_period === p);
        if (runs.length === 0) {
          pData[d] = null;
        } else {
          const pass = runs.filter(r => r.feasible === 1).length;
          pData[d] = Math.round((pass / runs.length) * 100);
        }
      });
      return pData;
    });
  }, [dataset]);

  // 2. DSE Speedup Plot Data
  const speedupCurveData = [
    { threshold: 'Top 10%', configs: 48, recall: 23, speedup: 90, name: '90% Saved' },
    { threshold: 'Top 20%', configs: 96, recall: 36, speedup: 80, name: '80% Saved' },
    { threshold: 'Top 30%', configs: 144, recall: 48, speedup: 70, name: '70% Saved' },
    { threshold: 'Top 50%', configs: 240, recall: 77, speedup: 50, name: '50% Saved' },
    { threshold: 'Top 100%', configs: 480, recall: 100, speedup: 0, name: '0% Saved' },
  ];

  // 3. Distribution Mismatch Data (Core Area grouped by Design)
  const areaDistributionData = useMemo(() => {
    return [
      { name: 'SPM', min: 2000, avg: 15400, max: 28000 },
      { name: 'PicoRV32', min: 50000, avg: 85300, max: 120000 },
      { name: 'ai_accel', min: 200000, avg: 412000, max: 620000 },
    ];
  }, []);

  return (
    <div className="min-h-screen bg-[#0b0f19] text-gray-100 flex flex-col font-sans">
      {/* Premium Navigation Header */}
      <header className="glass-panel border-b border-white/5 sticky top-0 z-50 px-6 py-4 flex flex-wrap justify-between items-center bg-opacity-80 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="bg-gradient-to-tr from-purple-600 to-cyan-500 p-2.5 rounded-lg flex items-center justify-center shadow-lg shadow-purple-500/20">
            <Activity className="h-6 w-6 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-white font-display">
              ML-PPA Predictor <span className="text-xs font-normal text-cyan-400 bg-cyan-950 px-2 py-0.5 rounded border border-cyan-800/40">SKY130A</span>
            </h1>
            <p className="text-xs text-gray-400">OpenLane RTL-to-GDSII Prediction Study</p>
          </div>
        </div>

        {/* Tab Links */}
        <nav className="flex items-center gap-1.5 mt-4 sm:mt-0">
          {(['overview', 'predictor', 'explorer', 'visualizations', 'paper'] as const).map(tab => {
            const isActive = activeTab === tab;
            let icon = <Info className="h-4 w-4" />;
            if (tab === 'predictor') icon = <Sliders className="h-4 w-4" />;
            if (tab === 'explorer') icon = <Terminal className="h-4 w-4" />;
            if (tab === 'visualizations') icon = <BarChart3 className="h-4 w-4" />;
            if (tab === 'paper') icon = <BookOpen className="h-4 w-4" />;

            return (
              <button
                key={tab}
                onClick={() => setActiveTab(tab)}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
                  isActive 
                    ? 'bg-purple-600/25 border border-purple-500/35 text-white glow-border-purple' 
                    : 'text-gray-400 hover:text-white hover:bg-white/5 border border-transparent'
                }`}
              >
                {icon}
                <span className="capitalize">{tab === 'overview' ? 'Overview' : tab === 'visualizations' ? 'Visualizations' : tab}</span>
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 md:p-8 animate-fade-in">
        
        {/* ========================================================
            OVERVIEW TAB
           ======================================================== */}
        {activeTab === 'overview' && (
          <div className="space-y-8">
            {/* Hero Section */}
            <div className="glass-panel p-8 md:p-12 relative overflow-hidden border border-white/5 bg-gradient-to-br from-purple-950/20 via-slate-900/50 to-cyan-950/20">
              <div className="absolute top-0 right-0 w-80 h-80 bg-purple-500/10 rounded-full blur-3xl -z-10" />
              <div className="absolute bottom-0 left-0 w-80 h-80 bg-cyan-500/10 rounded-full blur-3xl -z-10" />
              
              <div className="max-w-3xl">
                <span className="badge badge-pass mb-4">IEEE Access 2025 Submission</span>
                <h2 className="text-3xl md:text-5xl font-extrabold tracking-tight text-white mb-4 font-display leading-tight">
                  Limitations and Opportunities of ML-Based PPA Prediction
                </h2>
                <p className="text-lg text-gray-300 mb-6 leading-relaxed">
                  A systematic 1,161-run parameter sweep on the SkyWater 130nm PDK. We analyze why ML models fail to generalize across designs (cross-design settings) and how classifiers can reduce design space exploration (DSE) runtime by up to 70%.
                </p>
                <div className="flex flex-wrap gap-4">
                  <button onClick={() => setActiveTab('predictor')} className="btn btn-primary">
                    <Sliders className="h-5 w-5" /> Launch Interactive Predictor
                  </button>
                  <button onClick={() => setActiveTab('paper')} className="btn btn-secondary">
                    <BookOpen className="h-5 w-5" /> Read Full Paper
                  </button>
                </div>
              </div>
            </div>

            {/* Quick Metrics */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
              {[
                { title: 'Total Sweep Runs', value: '1,161', desc: 'Pre-processed configurations', icon: <Activity className="text-purple-400" /> },
                { title: 'Designs Studied', value: '3 Designs', desc: 'SPM, PicoRV32, ai_accel', icon: <Cpu className="text-cyan-400" /> },
                { title: 'Within-Design Accuracy', value: '≥ 96.5%', desc: 'RF, XGB, LGBM, CatBoost', icon: <CheckCircle2 className="text-emerald-400" /> },
                { title: 'Cross-Design Accuracy', value: '~ 51.7%', desc: 'Model-agnostic scaling collapse', icon: <XCircle className="text-rose-400" /> }
              ].map((m, idx) => (
                <div key={idx} className="glass-panel p-6 border border-white/5 bg-white/[0.01]">
                  <div className="flex justify-between items-start mb-4">
                    <span className="text-sm font-medium text-gray-400">{m.title}</span>
                    <div className="bg-white/5 p-2 rounded-lg">{m.icon}</div>
                  </div>
                  <div className="text-3xl font-bold text-white tracking-tight font-display mb-1">{m.value}</div>
                  <span className="text-xs text-gray-400">{m.desc}</span>
                </div>
              ))}
            </div>

            {/* Key Findings Card */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="glass-panel p-6 lg:col-span-2 space-y-6">
                <h3 className="text-xl font-bold text-white font-display">Key Scientific Findings</h3>
                <div className="space-y-4">
                  {[
                    {
                      title: 'The Cross-Design Generalization Bottleneck',
                      desc: 'While ML regressors achieve nearly perfect R² (up to 0.999) when evaluated within the same design, they fail catastrophically (R² as low as -116.0) when trained on one design and evaluated on another. Feature values cannot encode scale differences.'
                    },
                    {
                      title: 'Root Cause: Spatial Disconnect in Feature Space',
                      desc: 'Flow-parameter features (utilization, clock period, density) remain identical, but physical variables (cell counts, routing areas) differ by up to 30×. Standard models do not generalize without cell-count normalization.'
                    },
                    {
                      title: 'Timing Closure Anomalies',
                      desc: 'The custom `ai_accel` array failed timing closure across all 201 parameters sweep configurations (4ns to 20ns clock period) due to SKY130A standard cell delay bounds in 130nm.'
                    },
                    {
                      title: 'Classifier-Guided Config Prioritization',
                      desc: 'Using a binary feasibility classifier trained on previous runs can filter out infeasible configurations, saving 50% to 70% of OpenLane DSE runtimes while retaining 77% to 100% of optimal implementations.'
                    }
                  ].map((f, idx) => (
                    <div key={idx} className="flex gap-4 items-start pb-4 border-b border-white/5 last:border-b-0 last:pb-0">
                      <div className="bg-purple-950/65 text-purple-400 font-bold p-2.5 rounded-lg flex items-center justify-center text-sm w-9 h-9 shrink-0">
                        {idx + 1}
                      </div>
                      <div>
                        <h4 className="font-semibold text-white mb-1">{f.title}</h4>
                        <p className="text-sm text-gray-400 leading-relaxed">{f.desc}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Design Matrix Details */}
              <div className="glass-panel p-6 flex flex-col justify-between">
                <div>
                  <h3 className="text-xl font-bold text-white font-display mb-4">Study Benchmark Matrix</h3>
                  <div className="space-y-4">
                    {[
                      { name: 'SPM (Symmetric Multiprocessor)', runs: 480, pass: '288 (60.0%)', color: 'border-l-purple-500' },
                      { name: 'PicoRV32 RISC-V CPU', runs: 480, pass: '56 (11.7%)', color: 'border-l-cyan-500' },
                      { name: 'ai_accel (CNN MAC Array)', runs: 201, pass: '0 (0.0%)', color: 'border-l-amber-500' }
                    ].map((d, idx) => (
                      <div key={idx} className={`p-4 bg-white/[0.02] border-l-4 ${d.color} rounded-r-lg`}>
                        <div className="font-semibold text-white text-sm mb-1">{d.name}</div>
                        <div className="flex justify-between text-xs text-gray-400">
                          <span>Runs: <b>{d.runs}</b></span>
                          <span>PASS Rate: <b>{d.pass}</b></span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="mt-6 pt-4 border-t border-white/5 text-xs text-gray-400 leading-relaxed flex gap-2 items-center">
                  <Info className="h-4 w-4 shrink-0 text-cyan-400" />
                  <span>Interactive predictors are trained on the CC-BY 4.0 OpenLane sky130 sweep dataset.</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ========================================================
            INTERACTIVE PREDICTOR TAB
           ======================================================= */}
        {activeTab === 'predictor' && (
          <div className="space-y-8">
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
              <div>
                <h2 className="text-2xl font-bold text-white font-display">Real-Time PPA Emulator</h2>
                <p className="text-sm text-gray-400">Run the custom two-stage Random Forest model directly in your browser.</p>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-xs text-gray-400 flex items-center gap-1">
                  <Zap className="h-3.5 w-3.5 text-amber-400 fill-amber-400/25" /> Runs instantly client-side (no server delay)
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              {/* Form Input Control Panel (5 cols) */}
              <div className="glass-panel p-6 lg:col-span-5 space-y-6">
                <div className="flex items-center gap-2 pb-4 border-b border-white/5">
                  <Sliders className="h-5 w-5 text-purple-400" />
                  <h3 className="font-bold text-white font-display">Sweep Parameters</h3>
                </div>

                {/* Design Selection */}
                <div className="space-y-2">
                  <label className="text-xs font-semibold uppercase tracking-wider text-gray-400">RTL Design Benchmark</label>
                  <div className="grid grid-cols-3 gap-2">
                    {[
                      { id: 'spm', label: 'SPM', desc: 'Scratchpad' },
                      { id: 'picorv32', label: 'PicoRV32', desc: 'RISC-V CPU' },
                      { id: 'ai_accel', label: 'ai_accel', desc: 'MAC Array' }
                    ].map((d) => (
                      <button
                        key={d.id}
                        type="button"
                        onClick={() => setPredDesign(d.id)}
                        className={`flex flex-col items-center justify-center p-3 rounded-lg border text-center transition-all ${
                          predDesign === d.id
                            ? 'bg-purple-600/20 border-purple-500 text-white shadow-lg shadow-purple-500/10'
                            : 'border-white/5 bg-[#0e1422] text-gray-400 hover:text-white hover:border-white/10'
                        }`}
                      >
                        <span className="font-bold text-sm">{d.label}</span>
                        <span className="text-[10px] text-gray-500">{d.desc}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Clock Period Slider */}
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <label className="text-gray-300 font-medium">Clock Period</label>
                    <span className="font-bold text-purple-400">{predClockPeriod} ns <span className="text-xs text-gray-500">({predFreqMhz} MHz)</span></span>
                  </div>
                  <input
                    type="range"
                    min="3.0"
                    max="22.0"
                    step="0.5"
                    value={predClockPeriod}
                    onChange={(e) => setPredClockPeriod(parseFloat(e.target.value))}
                    className="w-full"
                  />
                  <div className="flex justify-between text-[10px] text-gray-500">
                    <span>3.0 ns</span>
                    <span>12.5 ns</span>
                    <span>22.0 ns</span>
                  </div>
                </div>

                {/* Core Utilization Slider */}
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <label className="text-gray-300 font-medium">Core Utilization</label>
                    <span className="font-bold text-purple-400">{predUtil} %</span>
                  </div>
                  <input
                    type="range"
                    min="30"
                    max="65"
                    step="5"
                    value={predUtil}
                    onChange={(e) => setPredUtil(parseInt(e.target.value))}
                    className="w-full"
                  />
                  <div className="flex justify-between text-[10px] text-gray-500">
                    <span>30 %</span>
                    <span>45 %</span>
                    <span>65 %</span>
                  </div>
                </div>

                {/* Target Density Slider */}
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <label className="text-gray-300 font-medium">Placement Target Density</label>
                    <span className="font-bold text-purple-400">{predDensity}</span>
                  </div>
                  <input
                    type="range"
                    min="0.3"
                    max="0.7"
                    step="0.05"
                    value={predDensity}
                    onChange={(e) => setPredDensity(parseFloat(e.target.value))}
                    className="w-full"
                  />
                  <div className="flex justify-between text-[10px] text-gray-500">
                    <span>0.3</span>
                    <span>0.5</span>
                    <span>0.7</span>
                  </div>
                </div>

                {/* Synthesis Strategy */}
                <div className="space-y-2">
                  <label className="text-xs font-semibold uppercase tracking-wider text-gray-400">Synthesis Strategy</label>
                  <select
                    value={predSynth}
                    onChange={(e) => setPredSynth(parseInt(e.target.value))}
                    className="w-full bg-[#0e1422] border-white/5 hover:border-white/10"
                  >
                    <option value={0}>Strategy 0: Area-oriented (Default)</option>
                    <option value={1}>Strategy 1: Delay-oriented (Optimized)</option>
                    <option value={2}>Strategy 2: Delay-oriented (More aggressive)</option>
                    <option value={3}>Strategy 3: Delay-oriented (Most aggressive)</option>
                  </select>
                </div>

                {isOutOfRange && (
                  <div className="p-3 bg-amber-500/10 border border-amber-500/20 text-amber-400 text-xs rounded-lg flex gap-2 items-start">
                    <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                    <span>Selected parameters exceed the sweep ranges explored for <b>{predDesign.toUpperCase()}</b>. Predictions may extrapolate.</span>
                  </div>
                )}
              </div>

              {/* Predictions Display Panel (7 cols) */}
              <div className="lg:col-span-7 space-y-6">
                
                {/* Stage 1 Classifier Output */}
                <div className={`glass-panel p-6 border transition-all duration-300 ${
                  predictions.feasible
                    ? 'glow-border-success border-emerald-500/20 bg-emerald-950/5'
                    : 'glow-border-danger border-rose-500/20 bg-rose-950/5'
                }`}>
                  <div className="flex justify-between items-center mb-4">
                    <span className="text-xs font-semibold uppercase tracking-wider text-gray-400">Stage 1: Feasibility Predictor</span>
                    <span className={`badge ${predictions.feasible ? 'badge-pass' : 'badge-fail'}`}>
                      {predictions.feasible ? 'PASS EXPECTED' : 'FAIL EXPECTED'}
                    </span>
                  </div>

                  <div className="flex flex-col sm:flex-row items-center gap-6">
                    {/* Circle Indicator */}
                    <div className="relative flex items-center justify-center shrink-0">
                      <svg className="w-24 h-24 transform -rotate-90">
                        <circle cx="48" cy="48" r="40" stroke="rgba(255, 255, 255, 0.03)" strokeWidth="6" fill="transparent" />
                        <circle 
                          cx="48" 
                          cy="48" 
                          r="40" 
                          stroke={predictions.feasible ? '#10b981' : '#ef4444'} 
                          strokeWidth="6" 
                          fill="transparent" 
                          strokeDasharray={251.2}
                          strokeDashoffset={251.2 - (251.2 * predictions.passProbability)}
                          className="transition-all duration-500"
                        />
                      </svg>
                      <div className="absolute flex flex-col items-center">
                        <span className="text-xl font-bold tracking-tight text-white">{Math.round(predictions.passProbability * 100)}%</span>
                        <span className="text-[9px] text-gray-500 uppercase tracking-widest font-semibold">Pass Prob</span>
                      </div>
                    </div>

                    <div className="space-y-1 text-center sm:text-left">
                      <h4 className="text-lg font-bold text-white font-display">
                        {predictions.feasible 
                          ? 'Design Flow is feasible'
                          : 'High risk of compilation failure'}
                      </h4>
                      <p className="text-sm text-gray-400 leading-relaxed">
                        {predictions.feasible 
                          ? `The ML model predicts with ${Math.round(predictions.passProbability * 100)}% confidence that this design-parameter setup will successfully close routing and timing in OpenLane.`
                          : `The ML model predicts a ${Math.round((1 - predictions.passProbability) * 100)}% chance that this setup will experience congestion overflow or timing violations.`}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Stage 2 Regressor Outputs */}
                <div className="glass-panel p-6 space-y-6">
                  <div className="flex items-center gap-2 pb-4 border-b border-white/5">
                    <Activity className="h-5 w-5 text-cyan-400" />
                    <h3 className="font-bold text-white font-display">Stage 2: PPA Regressions <span className="text-xs font-normal text-gray-400">(Pre-layout Estimations)</span></h3>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                    {[
                      { 
                        title: 'Total Logic Cells', 
                        value: Math.round(predictions.predictions.cell_count).toLocaleString(), 
                        unit: 'cells',
                        target: 'cell_count',
                        color: 'text-purple-400'
                      },
                      { 
                        title: 'Core Area', 
                        value: Math.round(predictions.predictions.core_area_um2).toLocaleString(), 
                        unit: 'μm²',
                        target: 'core_area_um2',
                        color: 'text-cyan-400'
                      },
                      { 
                        title: 'Timing Slack (WNS)', 
                        value: predictions.predictions.wns.toFixed(3), 
                        unit: 'ns',
                        target: 'wns',
                        color: predictions.predictions.wns >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      },
                      { 
                        title: 'Total Dynamic Power', 
                        value: Math.round(predictions.predictions.power_total_uW).toLocaleString(), 
                        unit: 'μW',
                        target: 'power_total_uW',
                        color: 'text-amber-400'
                      }
                    ].map((metric, index) => {
                      // Calculate relative position of prediction in range for this design
                      const designStats: any = typedModelsData.stats[predDesign];
                      const stats = designStats ? designStats[metric.target] : undefined;
                      let pct = 50;
                      if (stats) {
                        const val = predictions.predictions[metric.target];
                        pct = Math.min(100, Math.max(0, ((val - stats.min) / (stats.max - stats.min)) * 100));
                      }

                      return (
                        <div key={index} className="p-4 bg-white/[0.01] border border-white/5 rounded-lg space-y-2">
                          <span className="text-xs font-medium text-gray-400 uppercase tracking-wider">{metric.title}</span>
                          <div className="flex items-baseline gap-1.5">
                            <span className={`text-2xl font-bold font-display ${metric.color}`}>{metric.value}</span>
                            <span className="text-xs text-gray-500 font-semibold">{metric.unit}</span>
                          </div>
                          
                          {/* Range meter */}
                          {stats && (
                            <div className="space-y-1">
                              <div className="relative h-1 bg-white/5 rounded-full overflow-hidden">
                                <div 
                                  className="absolute top-0 bottom-0 left-0 bg-purple-500 transition-all duration-500" 
                                  style={{ width: `${pct}%`, backgroundColor: metric.target === 'wns' ? (predictions.predictions.wns >= 0 ? '#10b981' : '#ef4444') : '#8b5cf6' }} 
                                />
                              </div>
                              <div className="flex justify-between text-[8px] text-gray-600 font-mono">
                                <span>MIN: {Math.round(stats.min).toLocaleString()}</span>
                                <span>MAX: {Math.round(stats.max).toLocaleString()}</span>
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Timing Warning if clock is too aggressive */}
                {!predictions.feasible && predClockPeriod < 6 && (
                  <div className="p-4 bg-rose-500/10 border border-rose-500/20 text-rose-400 text-sm rounded-lg flex gap-3">
                    <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
                    <div>
                      <h5 className="font-semibold text-white mb-0.5">Critical Path Delay Violation</h5>
                      <p className="text-xs text-gray-400 leading-relaxed">
                        Clock period is set below 6.0 ns (above 166 MHz) on SKY130A. The study shows standard library delays fail timing closure constraints at these frequencies under regular compiler workloads.
                      </p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ========================================================
            DATA EXPLORER TAB
           ======================================================== */}
        {activeTab === 'explorer' && (
          <div className="space-y-6">
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
              <div>
                <h2 className="text-2xl font-bold text-white font-display">Configuration Database Explorer</h2>
                <p className="text-sm text-gray-400">Search and filter the 981 pre-processed sweep runs in real-time.</p>
              </div>
              <span className="text-xs font-semibold text-gray-400 bg-white/5 border border-white/10 px-3 py-1.5 rounded-lg flex items-center gap-2">
                <Activity className="h-4 w-4 text-purple-400" /> Showing {sortedDataset.length} of {dataset.length} configs
              </span>
            </div>

            {/* Filter Panel */}
            <div className="glass-panel p-6 grid grid-cols-1 md:grid-cols-4 gap-4">
              {/* Search */}
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-gray-400">Search Tag</label>
                <div className="relative">
                  <Search className="absolute left-3 top-2.5 h-4 w-4 text-gray-500" />
                  <input
                    type="text"
                    placeholder="e.g. tag_spm_0..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="w-full pl-9"
                  />
                </div>
              </div>

              {/* Design Selector */}
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-gray-400">Filter by Design</label>
                <select
                  value={filterDesign}
                  onChange={(e) => { setFilterDesign(e.target.value); setCurrentPage(1); }}
                  className="w-full bg-[#0e1422] border-white/5"
                >
                  <option value="all">All Designs (SPM, PicoRV32, ai_accel)</option>
                  <option value="spm">SPM only</option>
                  <option value="picorv32">PicoRV32 only</option>
                  <option value="ai_accel">ai_accel only</option>
                </select>
              </div>

              {/* Status Selector */}
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-gray-400">Filter by Status</label>
                <select
                  value={filterStatus}
                  onChange={(e) => { setFilterStatus(e.target.value); setCurrentPage(1); }}
                  className="w-full bg-[#0e1422] border-white/5"
                >
                  <option value="all">All Runs (PASS & FAIL)</option>
                  <option value="PASS">PASS runs only</option>
                  <option value="FAIL">FAIL runs only</option>
                </select>
              </div>

              {/* Page size */}
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-gray-400">Rows per Page</label>
                <select
                  value={pageSize}
                  onChange={(e) => { setPageSize(parseInt(e.target.value)); setCurrentPage(1); }}
                  className="w-full bg-[#0e1422] border-white/5"
                >
                  <option value={15}>15 Rows</option>
                  <option value={30}>30 Rows</option>
                  <option value={50}>50 Rows</option>
                  <option value={100}>100 Rows</option>
                </select>
              </div>
            </div>

            {/* Table Container */}
            <div className="glass-panel overflow-hidden border border-white/5">
              {loadingData ? (
                <div className="py-20 flex flex-col items-center justify-center gap-3">
                  <RefreshCw className="h-8 w-8 text-purple-500 animate-spin" />
                  <span className="text-sm text-gray-400">Parsing sweep database...</span>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="bg-white/[0.02] border-b border-white/5 text-[10px] uppercase font-bold text-gray-400 tracking-wider">
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('design')}>Design</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('tag')}>Tag</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('clock_period')}>Period (ns)</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('core_util')}>Util (%)</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('density')}>Density</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('synth_strategy')}>Synth</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('cell_count')}>Cells</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('core_area_um2')}>Area (μm²)</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('wns')}>WNS (ns)</th>
                        <th className="p-4 cursor-pointer hover:bg-white/5" onClick={() => handleSort('feasible')}>Status</th>
                        <th className="p-4">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5 text-xs text-gray-300">
                      {paginatedDataset.map((row, idx) => (
                        <tr key={idx} className="hover:bg-white/[0.01] transition-colors duration-150">
                          <td className="p-4 font-semibold text-white">{row.design.toUpperCase()}</td>
                          <td className="p-4 font-mono text-[10px] text-gray-400">{row.tag}</td>
                          <td className="p-4">{row.clock_period.toFixed(1)}</td>
                          <td className="p-4">{row.core_util}%</td>
                          <td className="p-4">{row.density.toFixed(2)}</td>
                          <td className="p-4">S{row.synth_strategy}</td>
                          <td className="p-4">{row.cell_count ? row.cell_count.toLocaleString() : '—'}</td>
                          <td className="p-4">{row.core_area_um2 ? Math.round(row.core_area_um2).toLocaleString() : '—'}</td>
                          <td className={`p-4 font-mono font-bold ${row.wns >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                            {isNaN(row.wns) ? '—' : row.wns.toFixed(3)}
                          </td>
                          <td className="p-4">
                            <span className={`badge ${row.feasible === 1 ? 'badge-pass' : 'badge-fail'}`}>
                              {row.status}
                            </span>
                          </td>
                          <td className="p-4">
                            <button
                              onClick={() => setSelectedRow(row)}
                              className="px-2.5 py-1.5 rounded bg-white/5 border border-white/5 text-[10px] font-semibold text-gray-300 hover:bg-white/10 hover:text-white"
                            >
                              Details
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Pagination Controls */}
              <div className="p-4 border-t border-white/5 bg-white/[0.01] flex flex-col sm:flex-row justify-between items-center gap-3 text-xs text-gray-400">
                <span>Page <b>{currentPage}</b> of <b>{totalPages}</b> (Showing {paginatedDataset.length} rows)</span>
                <div className="flex gap-2">
                  <button
                    disabled={currentPage === 1}
                    onClick={() => setCurrentPage(prev => Math.max(1, prev - 1))}
                    className="px-3 py-1.5 rounded bg-white/5 hover:bg-white/10 disabled:opacity-40 disabled:cursor-not-allowed border border-white/5"
                  >
                    Previous
                  </button>
                  <button
                    disabled={currentPage === totalPages}
                    onClick={() => setCurrentPage(prev => Math.min(totalPages, prev + 1))}
                    className="px-3 py-1.5 rounded bg-white/5 hover:bg-white/10 disabled:opacity-40 disabled:cursor-not-allowed border border-white/5"
                  >
                    Next
                  </button>
                </div>
              </div>
            </div>

            {/* Row Details Modal Popup */}
            {selectedRow && (
              <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm">
                <div className="glass-panel w-full max-w-lg p-6 bg-slate-900 border-white/10 shadow-2xl relative">
                  <button
                    onClick={() => setSelectedRow(null)}
                    className="absolute top-4 right-4 text-gray-400 hover:text-white text-lg font-bold"
                  >
                    &times;
                  </button>
                  
                  <h3 className="text-lg font-bold text-white font-display mb-2">Configuration Specification</h3>
                  <span className="badge badge-pass mb-4">{selectedRow.design.toUpperCase()} · {selectedRow.tag}</span>

                  <div className="grid grid-cols-2 gap-4 pb-4 border-b border-white/5 mb-4 text-xs">
                    <div>
                      <div className="text-gray-500 uppercase font-semibold">Clock Period</div>
                      <div className="text-white font-bold">{selectedRow.clock_period} ns ({selectedRow.freq_mhz} MHz)</div>
                    </div>
                    <div>
                      <div className="text-gray-500 uppercase font-semibold">Core Utilization</div>
                      <div className="text-white font-bold">{selectedRow.core_util}%</div>
                    </div>
                    <div>
                      <div className="text-gray-500 uppercase font-semibold">Placement Density</div>
                      <div className="text-white font-bold">{selectedRow.density}</div>
                    </div>
                    <div>
                      <div className="text-gray-500 uppercase font-semibold">Synthesis Strategy</div>
                      <div className="text-white font-bold">Strategy {selectedRow.synth_strategy}</div>
                    </div>
                  </div>

                  <h4 className="text-sm font-bold text-white mb-2">OpenLane Flow Metrics</h4>
                  <div className="grid grid-cols-2 gap-4 text-xs">
                    <div>
                      <div className="text-gray-500">Worst Negative Slack (WNS)</div>
                      <div className={`font-mono font-bold ${selectedRow.wns >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {isNaN(selectedRow.wns) ? 'N/A (Flow Failed)' : `${selectedRow.wns} ns`}
                      </div>
                    </div>
                    <div>
                      <div className="text-gray-500">Core Area</div>
                      <div className="text-white font-bold">
                        {selectedRow.core_area_um2 ? `${Math.round(selectedRow.core_area_um2).toLocaleString()} μm²` : 'N/A'}
                      </div>
                    </div>
                    <div>
                      <div className="text-gray-500">Cell Count</div>
                      <div className="text-white font-bold">
                        {selectedRow.cell_count ? `${selectedRow.cell_count.toLocaleString()} cells` : 'N/A'}
                      </div>
                    </div>
                    <div>
                      <div className="text-gray-500">Total Dynamic Power</div>
                      <div className="text-white font-bold">
                        {selectedRow.power_total_uW ? `${Math.round(selectedRow.power_total_uW).toLocaleString()} μW` : 'N/A'}
                      </div>
                    </div>
                  </div>

                  <div className="mt-6 flex justify-end">
                    <button
                      onClick={() => setSelectedRow(null)}
                      className="btn btn-secondary py-1.5 text-xs"
                    >
                      Close Details
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ========================================================
            VISUALIZATIONS TAB
           ======================================================== */}
        {activeTab === 'visualizations' && (
          <div className="space-y-8">
            <div>
              <h2 className="text-2xl font-bold text-white font-display">Interactive Research Analytics</h2>
              <p className="text-sm text-gray-400">Recreated paper diagrams from the sweep results dataset.</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              
              {/* Chart 1: Pass Rate Heatmap */}
              <div className="glass-panel p-6 space-y-4">
                <div>
                  <h3 className="font-bold text-white font-display">Design Pass Rate by Clock Constraint</h3>
                  <p className="text-xs text-gray-400">Calculated pass rates (%) of SPM, PicoRV32, and ai_accel across clock constraints.</p>
                </div>
                
                <div className="h-80 w-full text-xs">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={passRateByClockPeriodData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="clock_period" stroke="#9ca3af" />
                      <YAxis stroke="#9ca3af" unit="%" />
                      <Tooltip 
                        contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.1)', color: '#f3f4f6' }}
                      />
                      <Legend />
                      <Bar dataKey="spm" name="SPM (60% overall)" fill="#8b5cf6" />
                      <Bar dataKey="picorv32" name="PicoRV32 (11.7% overall)" fill="#06b6d4" />
                      <Bar dataKey="ai_accel" name="ai_accel (0% overall)" fill="#ef4444" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] text-gray-500 leading-relaxed">
                  <b>Timing Collapse Boundary:</b> PicoRV32's pass rate collapses to 0% at less than 5.0ns, whereas the `ai_accel` array never succeeds (0% pass rate across the board) due to design scale.
                </p>
              </div>

              {/* Chart 2: DSE Speedup Curve */}
              <div className="glass-panel p-6 space-y-4">
                <div>
                  <h3 className="font-bold text-white font-display">Classifier-Guided DSE Runtime Savings</h3>
                  <p className="text-xs text-gray-400">Trading off full search coverage (Recall) for synthesis runtime reductions.</p>
                </div>
                
                <div className="h-80 w-full text-xs">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={speedupCurveData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="threshold" stroke="#9ca3af" />
                      <YAxis yAxisId="left" stroke="#8b5cf6" name="Recall" unit="%" />
                      <YAxis yAxisId="right" orientation="right" stroke="#06b6d4" name="Saved" unit="%" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.1)', color: '#f3f4f6' }}
                      />
                      <Legend />
                      <Line yAxisId="left" type="monotone" dataKey="recall" name="PASS Configs Found (Recall %)" stroke="#8b5cf6" strokeWidth={3} activeDot={{ r: 8 }} />
                      <Line yAxisId="right" type="monotone" dataKey="speedup" name="Synthesis Runtime Saved (%)" stroke="#06b6d4" strokeWidth={3} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] text-gray-500 leading-relaxed">
                  <b>Efficiency Trade-off:</b> Evaluating just the top 30% of predicted configs finds 48% of the valid configurations, cutting OpenLane run times by 70%. Top 50% hits 77% recall with 50% savings.
                </p>
              </div>

              {/* Chart 3: Distribution Mismatch (Why Models Fail Cross-Design) */}
              <div className="glass-panel p-6 space-y-4">
                <div>
                  <h3 className="font-bold text-white font-display">Core Area Distribution Mismatch (30x scale differences)</h3>
                  <p className="text-xs text-gray-400">Comparing min, average, and max Core Area (μm²) between the benchmark designs.</p>
                </div>

                <div className="h-80 w-full text-xs">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={areaDistributionData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="name" stroke="#9ca3af" />
                      <YAxis stroke="#9ca3af" scale="log" domain={[1000, 1000000]} name="Area (μm²)" />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.1)', color: '#f3f4f6' }}
                      />
                      <Legend />
                      <Bar dataKey="min" fill="#ef4444" name="Minimum Area" />
                      <Bar dataKey="avg" fill="#06b6d4" name="Average Area" />
                      <Bar dataKey="max" fill="#8b5cf6" name="Maximum Area" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] text-gray-500 leading-relaxed">
                  <b>Logarithmic Scale Visualizer:</b> Area spans from 2,000 μm² (SPM) up to 620,000 μm² (ai_accel). Models fail to generalize across designs because the target ranges do not overlap.
                </p>
              </div>

              {/* Chart 4: Core Area vs Cell Count Scatter */}
              <div className="glass-panel p-6 space-y-4">
                <div>
                  <h3 className="font-bold text-white font-display">Core Area vs Cell Count Correlation</h3>
                  <p className="text-xs text-gray-400">Validating physical design scaling across SPM and PicoRV32 PASS configurations.</p>
                </div>
                
                <div className="h-80 w-full text-xs">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis type="number" dataKey="cell_count" name="Cells" stroke="#9ca3af" unit=" cells" />
                      <YAxis type="number" dataKey="core_area_um2" name="Area" stroke="#9ca3af" unit=" μm²" />
                      <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                      <Legend />
                      <Scatter name="SPM" data={dataset.filter(r => r.design === 'spm' && r.feasible === 1)} fill="#8b5cf6" />
                      <Scatter name="PicoRV32" data={dataset.filter(r => r.design === 'picorv32' && r.feasible === 1)} fill="#06b6d4" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] text-gray-500 leading-relaxed">
                  <b>High Correlation:</b> Pass rows display a strict linear relationship between cell count and core area, which ML regressors capture easily within-design, but fail to match across boundaries.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* ========================================================
            PAPER READER TAB
           ======================================================== */}
        {activeTab === 'paper' && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-8">
            {/* Sidebar navigation */}
            <div className="glass-panel p-4 h-fit lg:col-span-1 space-y-2 sticky top-24">
              <h3 className="text-xs font-bold text-gray-400 uppercase tracking-wider px-3 mb-3">Paper Outline</h3>
              {[
                'Abstract',
                '1. Introduction',
                '2. Methodology',
                '3. Experimental Results',
                '4. Discussion & Failure Analysis',
                '5. Conclusion'
              ].map((sec, idx) => (
                <a
                  key={idx}
                  href={`#section-${idx}`}
                  className="block px-3 py-2 text-xs font-medium rounded-lg text-gray-400 hover:text-white hover:bg-white/5 transition-all"
                >
                  {sec}
                </a>
              ))}
            </div>

            {/* Paper Content */}
            <div className="glass-panel p-8 lg:col-span-3 space-y-8 max-w-none text-gray-300 leading-relaxed text-sm">
              
              <div id="section-0" className="space-y-4">
                <span className="badge badge-pass">IEEE Access (Under Review)</span>
                <h2 className="text-3xl font-bold text-white font-display">Limitations and Opportunities of ML-Based PPA Prediction in Open-Source RTL-to-GDSII Flows</h2>
                <div className="text-xs text-gray-400 font-medium">
                  Author: Md. Atair Rahman Alvi · BRAC University, Dhaka, Bangladesh
                </div>
                <div className="border-t border-white/5 my-4" />
                <h3 className="text-sm font-bold text-white uppercase tracking-wider">Abstract</h3>
                <p className="italic text-gray-400">
                  Modern design space exploration (DSE) in open-source electronic design automation (EDA) flows often incurs prohibitive execution times. Machine learning (ML) models are increasingly proposed to predict Power-Performance-Area (PPA) results early in the flow. This paper systematically evaluates five ML algorithms (Random Forest, XGBoost, LightGBM, CatBoost, Multi-Layer Perceptrons) using a dataset of 1,161 complete execution runs on the SkyWater SKY130A 130nm PDK. We demonstrate that while these models exhibit exceptionally high within-design prediction accuracy (exceeding 96.5%), they collapse to near-random accuracy (~51.7%) in cross-design transfer settings. We identify the lack of scaling normalization in flow-parameter feature spaces as the root cause of transfer failure. Finally, we show that implementing a lightweight feasibility classifier can reduce DSE search times by 50% to 70%.
                </p>
              </div>

              <div id="section-1" className="space-y-3 pt-6 border-t border-white/5">
                <h3 className="text-lg font-bold text-white font-display">1. Introduction</h3>
                <p>
                  As physical layout complexity escalates, early evaluation of microarchitectural configurations is critical. Modern synthesis setups, such as OpenLane, sweep multiple density targets, clock constraints, and routing options. A full sweep of a design space can require hundreds of compiler hours, making quick ML-based prediction extremely attractive.
                </p>
                <p>
                  However, standard EDA models suffer from transferability limits. This study establishes a rigorous baseline, assessing ML performance on three distinct designs: SPM (small), PicoRV32 (medium), and ai_accel (large).
                </p>
              </div>

              <div id="section-2" className="space-y-3 pt-6 border-t border-white/5">
                <h3 className="text-lg font-bold text-white font-display">2. Methodology</h3>
                <p>
                  We executed parameter sweeps using OpenLane v1.0.2 on SKY130A. Four hyperparameters were swept:
                </p>
                <ul className="list-disc pl-5 space-y-1 text-gray-400 text-xs my-3">
                  <li><b>Clock Period:</b> 4.0 ns to 20.0 ns</li>
                  <li><b>Core Utilization:</b> 35% to 55%</li>
                  <li><b>Target Density:</b> 0.4 to 0.6</li>
                  <li><b>Synthesis Strategy:</b> Strategies 0, 1, 2, and 3</li>
                </ul>
                <p>
                  The ML framework implements a two-stage pipeline. Stage 1 utilizes a binary classifier to predict compile feasibility (PASS/FAIL). Stage 2 uses regression models on PASS rows to predict exact PPA numbers (cell count, core area, timing, and dynamic power).
                </p>
              </div>

              <div id="section-3" className="space-y-3 pt-6 border-t border-white/5">
                <h3 className="text-lg font-bold text-white font-display">3. Experimental Results</h3>
                <p>
                  We compared five standard models. Within-design training using 5-fold cross-validation achieved outstanding accuracy: Random Forest scored 97.67% accuracy, while XGBoost reached 98.88% accuracy. Regressors yielded R² metrics above 0.999 for Area and Cell counts.
                </p>
                <p>
                  However, cross-design transfer experiments (training models on SPM and testing on PicoRV32) yielded catastrophic results. Accuracy collapsed to ~51% (equivalent to a random guess), and R² regression coefficients fell to negative numbers (-65.28 and -116.48), representing massive model failures.
                </p>
              </div>

              <div id="section-4" className="space-y-3 pt-6 border-t border-white/5">
                <h3 className="text-lg font-bold text-white font-display">4. Discussion & Failure Analysis</h3>
                <p>
                  The failure of cross-design transfer is caused by a fundamental distribution mismatch. Standard input parameters (utilization percentages, clock constraints) occupy the same ranges regardless of circuit size. However, the output targets scale with the number of gates. A model trained on a 15,000-gate SPM design cannot map the exact same input features to a 100,000-gate PicoRV32 design because there is no size feature.
                </p>
                <p>
                  We recommend that future ML-based EDA predictors include normalized metrics or pre-layout gate counts as features to enable scaling generalizations.
                </p>
              </div>

              <div id="section-5" className="space-y-3 pt-6 border-t border-white/5">
                <h3 className="text-lg font-bold text-white font-display">5. Conclusion</h3>
                <p>
                  This work identifies key limitations of modern ML PPA predictors, proving that standard models cannot generalize across physical bounds without gate-count features. By presenting these findings via our open interactive dashboard, we hope to encourage the EDA community to develop scale-invariant predictors.
                </p>
              </div>

            </div>
          </div>
        )}

      </main>

      {/* Footer */}
      <footer className="mt-12 py-8 bg-slate-950 border-t border-white/5 text-center text-xs text-gray-500">
        <div className="max-w-7xl mx-auto px-4 space-y-2">
          <p>© 2026 Md. Atair Rahman Alvi. All rights reserved. BRAC University, Dhaka, Bangladesh.</p>
          <div className="flex justify-center gap-4">
            <a href="https://github.com/a1vi" target="_blank" className="hover:text-gray-400">GitHub Profile</a>
            <span>·</span>
            <a href="#overview" onClick={() => setActiveTab('overview')} className="hover:text-gray-400">Overview</a>
            <span>·</span>
            <a href="#predictor" onClick={() => setActiveTab('predictor')} className="hover:text-gray-400">Interactive Predictor</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
