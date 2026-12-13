global started multi_before multi_after all_noise phase_two winner first_values;
started = 0;
multi_before = 0;
multi_after = 0;
all_noise = 0;
phase_two = 0;
first_values = zeros(1, 100);
source(fullfile(fileparts(mfilename('fullpath')), 'runtime_one.m'));
dlmwrite('initial.csv', first_values, 'precision', '%.17g');
dlmwrite('winner.csv', winner, 'precision', '%.17g');
dlmwrite('stats.csv', [audit_count audit_best started all_noise multi_before ...
                       multi_after audit_probe_calls phase_two], 'precision', '%.17g');
