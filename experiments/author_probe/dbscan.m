function [labels, core] = dbscan(points, radius, min_pts)
    n = rows(points);
    distances_sq = zeros(n, n);
    for j = 1:columns(points)
        delta = points(:, j) - points(:, j).';
        distances_sq += delta.^2;
    end
    neighbors = distances_sq <= radius^2;
    core = sum(neighbors, 2) >= min_pts;
    labels = -ones(n, 1);
    label = 0;
    for start = find(core).'
        if labels(start) ~= -1
            continue
        end
        label += 1;
        labels(start) = label;
        queue = start;
        head = 1;
        while head <= numel(queue)
            point = queue(head);
            head += 1;
            reached = find(neighbors(:, point) & labels == -1);
            labels(reached) = label;
            queue = [queue; reached(core(reached))];
        end
    end
end
