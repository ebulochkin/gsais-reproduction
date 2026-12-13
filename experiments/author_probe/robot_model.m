function model = robot_model(dimension)
    bounds = dlmread('map.csv', ',');
    model = struct('Name', 'Robot', 'Dimension', dimension);
    model.Min = bounds(1);
    model.Max = bounds(2);
    model.start_y = bounds(3);
    model.goal_y = bounds(4);
    model.tolerance = bounds(5);
    model.x = bounds(6:end);
    model.dx = diff(model.x);
    model.obstacles = dlmread('disks.csv', ',');
    model.penalty = 1 + sum(hypot(model.dx, model.Max - model.Min + 2 * model.tolerance));
end
