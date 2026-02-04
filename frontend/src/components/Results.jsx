
import { FileText, Activity, BarChart2, Zap } from 'lucide-react';

const Results = ({ result }) => {
    const { text_output, graphs } = result;

    return (
        <div className="w-full space-y-8 animate-slide-up">

            {/* Analysis Report */}
            <div className="p-8 rounded-3xl bg-slate-800/50 border border-slate-700 backdrop-blur-sm shadow-xl">
                <h2 className="text-2xl font-bold text-slate-200 mb-6 flex items-center gap-3">
                    <FileText className="text-indigo-400" />
                    Analysis Report
                </h2>
                <div className="bg-slate-900 rounded-xl p-6 border border-slate-700/50 overflow-x-auto">
                    <pre className="text-sm text-slate-300 font-mono whitespace-pre-wrap leading-relaxed">
                        {text_output}
                    </pre>
                </div>
            </div>

            {/* Visualizations Grid */}
            <div className="grid grid-cols-1 gap-8">

                {/* Seizure Probability */}
                <GraphCard
                    title="Seizure Probability"
                    icon={<Activity className="text-emerald-400" />}
                    image={graphs.seizure_probability}
                    desc="Probability of seizure activity over time (Full EDF)."
                />

                {/* Sustained Seizure Activity */}
                <GraphCard
                    title="Sustained Seizure Activity"
                    icon={<Zap className="text-yellow-400" />}
                    image={graphs.sustained_seizure}
                    desc="Highlighted regions with sustained seizure activity (≥ 20s)."
                />

                {/* Temporal Importance */}
                <GraphCard
                    title="Temporal Importance"
                    icon={<Activity className="text-blue-400" />}
                    image={graphs.temporal_importance}
                    desc="Relative importance of time windows contributing to the prediction."
                />

                {/* Channel Importance */}
                <GraphCard
                    title="Channel Importance"
                    icon={<BarChart2 className="text-purple-400" />}
                    image={graphs.channel_importance}
                    desc="Top EEG channels contributing to the model's decision."
                />

            </div>
        </div>
    );
};

const GraphCard = ({ title, icon, image, desc }) => (
    <div className="p-6 rounded-3xl bg-slate-800/50 border border-slate-700 backdrop-blur-sm shadow-xl flex flex-col h-full">
        <h3 className="text-xl font-bold text-slate-200 mb-2 flex items-center gap-3">
            {icon}
            {title}
        </h3>
        <p className="text-slate-400 text-sm mb-4 min-h-[40px]">{desc}</p>
        <div className="rounded-xl overflow-hidden border border-slate-700 bg-slate-900 mt-auto">
            <img
                src={image}
                alt={title}
                className="w-full h-auto object-contain hover:scale-105 transition-transform duration-500"
            />
        </div>
    </div>
)

export default Results;
