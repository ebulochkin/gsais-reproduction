runtime_args = argv();
function_id = str2double(runtime_args{1}) - 15;
runtime_dimension = str2double(runtime_args{2});
runtime_seed = str2double(runtime_args{3});
runtime_mode = runtime_args{5};
runtime_budget = str2double(runtime_args{6});

global audit_cap audit_count audit_best audit_setup audit_generations;
global audit_probes audit_probe_calls audit_probe_improvements;
audit_cap = Inf;
if strcmp(runtime_mode, 'evaluations')
    audit_cap = runtime_budget;
end
audit_count = 0;
audit_best = Inf;
audit_setup = 0;
audit_generations = 0;
audit_probes = str2double(runtime_args{7});
audit_probe_calls = 0;
audit_probe_improvements = 0;

try
    source(fullfile(fileparts(mfilename('fullpath')), 'run_one.m'));
    completed_best = sprintf('%.17g', best);
catch failure
    if ~strcmp(failure.identifier, 'GSAIS:EvaluationCap')
        rethrow(failure);
    end
    elapsed = toc(clock_id);
    completed_best = '';
end
fprintf('AUDIT_RUNTIME,%d,%d,%d,%s,%.10g,%d,%.17g,%s,%d,%d,%d,%.9g,%d,%d\n', ...
        function_id, runtime_dimension, runtime_seed, runtime_mode, runtime_budget, ...
        audit_probes, audit_best, completed_best, audit_count, audit_setup, ...
        audit_generations, elapsed, audit_probe_calls, audit_probe_improvements);
