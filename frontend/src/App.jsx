
import { useState } from 'react';
import axios from 'axios';
import Upload from './components/Upload';
import Results from './components/Results';
import { Activity } from 'lucide-react';

function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleUpload = async (file) => {
    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post('http://localhost:8000/run_full_edf', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.error || 'An error occurred during inference.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-50 font-sans selection:bg-indigo-500 selection:text-white">
      <div className="max-w-7xl mx-auto px-6 py-12">

        {/* Header */}
        <header className="mb-12 text-center">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-indigo-500/20 text-indigo-400 mb-6 ring-1 ring-indigo-500/50 shadow-lg shadow-indigo-500/20">
            <Activity size={32} />
          </div>
          <h1 className="text-4xl md:text-5xl font-bold bg-gradient-to-r from-indigo-400 to-cyan-400 bg-clip-text text-transparent mb-4">
            Epilepsy Detection System
          </h1>
          <p className="text-slate-400 text-lg max-w-2xl mx-auto">
            Upload an EDF file to generate a comprehensive seizure analysis report, including temporal probability and channel importance.
          </p>
        </header>

        {/* Main Content */}
        <main className="space-y-8">
          <Upload onUpload={handleUpload} loading={loading} />

          {error && (
            <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/20 text-red-400 text-center animate-fade-in">
              {error}
            </div>
          )}

          {result && <Results result={result} />}
        </main>

        {/* Footer */}
        <footer className="mt-20 text-center text-slate-600 text-sm">
          <p>Powered by PyTorch & Captum • Deep Learning Seizure Analysis</p>
        </footer>
      </div>
    </div>
  );
}

export default App;
