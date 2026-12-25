import { BrowserRouter, Link, Route, Routes } from 'react-router-dom';
import { ScanEye } from 'lucide-react';
import { DashboardPage } from './pages/DashboardPage';
import { VideoExplorerPage } from './pages/VideoExplorerPage';

export function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-slate-950 text-slate-100">
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-[1600px] items-center justify-between px-4 sm:px-6 lg:px-8">
            <Link to="/" className="flex items-center gap-2.5 text-white">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
                <ScanEye className="h-4 w-4" />
              </span>
              <span className="text-base font-semibold tracking-tight">VisionFlow</span>
            </Link>

            <nav className="flex items-center gap-4 text-xs">
              <Link
                to="/"
                className="font-medium text-slate-300 transition hover:text-cyan-300"
              >
                Dashboard
              </Link>
              <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-300">
                Phase 3 · Events &amp; Graph
              </span>
            </nav>
          </div>
        </header>

        <main>
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/videos/:videoId" element={<VideoExplorerPage />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

export default App;
