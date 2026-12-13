function score = robot_cost(heights, model)
    % Segment clearance against each inflated disk, in physical coordinates.
    y = [model.start_y, heights, model.goal_y];
    dy = diff(y);
    cx = model.obstacles(:, 1) - model.x(1:end-1);
    cy = model.obstacles(:, 2) - y(1:end-1);
    t = (cx .* model.dx + cy .* dy) ./ (model.dx.^2 + dy.^2);
    t = max(0, min(1, t));
    clearance = hypot(cx - t .* model.dx, cy - t .* dy) - model.obstacles(:, 3);
    penetration = sum(max(0, -clearance(:) - model.tolerance));
    % All x stations and all decoded y bounds are inside the wall margin.
    score = sum(hypot(model.dx, dy)) + model.penalty * ((penetration > 0) + penetration);
end
