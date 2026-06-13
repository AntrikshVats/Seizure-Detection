
import { useState, useRef } from 'react';
import { UploadCloud, File as FileIcon, Loader2 } from 'lucide-react';

const Upload = ({ onUpload, loading }) => {
    const [dragActive, setDragActive] = useState(false);
    const [file, setFile] = useState(null);
    const inputRef = useRef(null);

    const handleDrag = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === 'dragenter' || e.type === 'dragover') {
            setDragActive(true);
        } else if (e.type === 'dragleave') {
            setDragActive(false);
        }
    };

    const handleDrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            const selectedFile = e.dataTransfer.files[0];
            setFile(selectedFile);
        }
    };

    const handleChange = (e) => {
        e.preventDefault();
        if (e.target.files && e.target.files[0]) {
            setFile(e.target.files[0]);
        }
    };

    const handleSubmit = () => {
        if (file) {
            onUpload(file);
        }
    };

    return (
        <div className="w-full max-w-2xl mx-auto">
            <div
                className={`relative group rounded-3xl border-2 border-dashed transition-all duration-300 ease-out
          ${dragActive ? 'border-indigo-500 bg-indigo-500/10 scale-[1.02]' : 'border-slate-700 bg-slate-800/50 hover:border-slate-600'}
          ${loading ? 'opacity-50 pointer-events-none' : ''}
        `}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
            >
                <input
                    ref={inputRef}
                    type="file"
                    className="hidden"
                    accept=".edf"
                    onChange={handleChange}
                />

                <div className="p-10 flex flex-col items-center justify-center text-center">
                    {!file ? (
                        <>
                            <div className="w-20 h-20 mb-6 rounded-full bg-slate-800 flex items-center justify-center group-hover:scale-110 transition-transform duration-300">
                                <UploadCloud className="w-10 h-10 text-indigo-400" />
                            </div>
                            <p className="text-xl font-medium text-slate-200 mb-2">
                                Drag & drop your EDF file here
                            </p>
                            <p className="text-slate-400 mb-6">or click to browse</p>
                            <button
                                onClick={() => inputRef.current?.click()}
                                className="px-6 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors shadow-lg shadow-indigo-500/25"
                            >
                                Select File
                            </button>
                        </>
                    ) : (
                        <>
                            <div className="w-20 h-20 mb-6 rounded-full bg-slate-800 flex items-center justify-center">
                                <FileIcon className="w-10 h-10 text-emerald-400" />
                            </div>
                            <p className="text-xl font-medium text-slate-200 mb-2 overflow-hidden text-ellipsis w-full px-4">
                                {file.name}
                            </p>
                            <p className="text-slate-400 mb-6">
                                {(file.size / 1024 / 1024).toFixed(2)} MB
                            </p>
                            <div className="flex gap-4">
                                <button
                                    onClick={() => setFile(null)}
                                    className="px-6 py-2.5 rounded-xl bg-slate-700 hover:bg-slate-600 text-slate-200 font-medium transition-colors"
                                >
                                    Change
                                </button>
                                <button
                                    onClick={handleSubmit}
                                    disabled={loading}
                                    className="px-6 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium transition-colors shadow-lg shadow-indigo-500/25 flex items-center gap-2"
                                >
                                    {loading && <Loader2 className="w-4 h-4 animate-spin" />}
                                    {loading ? 'Analyzing...' : 'Analyze'}
                                </button>
                            </div>
                        </>
                    )}
                </div>
            </div>
        </div>
    );
};

export default Upload;
