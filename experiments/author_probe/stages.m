% Audit identical populations using the actual release's clustering helpers.
addpath(genpath(getenv('GSAIS_AUTHOR_CHECKOUT')));
addpath(getenv('GSAIS_STATISTICS_PATH'));
addpath(fileparts(mfilename('fullpath')));
addpath(getenv('GSAIS_SILHOUETTE_PATH'));
Info.Npop = 100;
Info.alpha_eps = 0.55;
Info.MinPts = 2;
Info.alpha = 0.25;
Info.gamma = 0.33;
files = dir('input-*.csv');
for i = 1:numel(files)
    sample = dlmread(files(i).name, ',');
    x = sample(:, 1:end-1);
    pop = struct('Cost', num2cell(sample(:,end)));
    [labels, k, ~, ~, ~, clusters] = PerformDBSCANWithSilhouette(x, pop, Info);
    clusters = AssignPredatorPreyRoles(clusters, 100, 0.25);
    [eligible, scores] = UpdateClusterFitnessAndFilter(clusters, Info);
    weights = CalculateSelectionProportions(eligible);
    % Store the associated quota per member, marking excluded groups by -1.
    output = [labels - 1, -ones(rows(x), 1)];
    for j = 1:numel(eligible)
        output(labels == eligible(j).Label, 2) = round(weights(j) * Info.Npop);
    end
    dlmwrite(strrep(files(i).name, 'input-', 'output-'), output);
end
