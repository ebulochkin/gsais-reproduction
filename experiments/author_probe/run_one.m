this_dir = fileparts(mfilename('fullpath'));
addpath(genpath(getenv('GSAIS_AUTHOR_CHECKOUT')));
addpath(getenv('GSAIS_STATISTICS_PATH'));
addpath(fullfile(getenv('GSAIS_STATISTICS_PATH'), 'dist_fun'));
addpath(this_dir);
addpath(getenv('GSAIS_SILHOUETTE_PATH'));
args = argv();
index = str2double(args{1});
dimension = str2double(args{2});
seed = str2double(args{3});
seconds = str2double(args{4});
rng(seed, 'twister');

Info.Iteration = 100000000;
Info.TimeLimit = seconds;
Info.regenerate = 0.1;
Info.Npop = 100;
Info.PCrossover = 0.75;
Info.Crossover_gamma = 0.5;
Info.PMutation = 0.2;
Info.Mutation_gamma = 0.05;
Info.cluster_sizes = max(2, round(sqrt(Info.Npop / 2)));
Info.alpha_eps = 0.55;
Info.MinPts = 2;
Info.alpha = 0.25;
Info.gamma = 0.33;
if exist('map.csv', 'file') == 2 && exist('first_values', 'var')
    Info.Model = robot_model(dimension);
else
    Info.Model = FinalModel(index, dimension);
end

population = repmat(struct('Position', [], 'Cost', []), Info.Npop, 1);
reservoir = population(1:round(Info.Npop * Info.regenerate));
if exist('points.csv', 'file') == 2 && exist('first_values', 'var')
    common_points = dlmread('points.csv', ',');
    assert(isequal(size(common_points), [Info.Npop dimension]));
end
for k = 1:numel(population)
    if exist('common_points', 'var')
        x = common_points(k, :);
    else
        x = RandomSolution(Info.Model);
    end
    population(k) = struct('Position', x, 'Cost', Cost(x, Info.Model));
end
for k = 1:numel(reservoir)
    x = RandomSolution(Info.Model);
    reservoir(k) = struct('Position', x, 'Cost', Cost(x, Info.Model));
end

clock_id = tic();
[best, trace] = Algorithm_GSAIS_DBSCAN_Benchmark(population, Info, reservoir);
elapsed = toc(clock_id);
global NFE;
fprintf('AUDIT,%d,%d,%d,%.17g,%d,%.9g,%d\n', index - 15, dimension, seed, best, numel(trace), elapsed, NFE);
