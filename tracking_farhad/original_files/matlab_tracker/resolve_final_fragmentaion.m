function Tracks = resolve_final_fragmentaion(Tracks,max_gap_s,pos_th,speed_th,yaw_th,w,min_move)

dt = 0.1;
maxGap = round(max_gap_s/dt);

%% Find and merge fragmented dynamic tracks
while true
    best = inf;
    pair = [];

    for i = 1:size(Tracks,1)
        ki = find(cellfun(@isstruct,Tracks(i,:)));

        if isempty(ki) || Tracks{i,ki(1)}.is_static
            continue
        end

        for j = 1:size(Tracks,1)
            if i==j, continue; end

            kj = find(cellfun(@isstruct,Tracks(j,:)));

            if isempty(kj) || Tracks{j,kj(1)}.is_static || ...
                    ki(1)>=kj(1) || kj(end)<=ki(end)
                continue
            end

            gap = kj(1)-ki(end);
            q = intersect(ki,kj);

            % One unsigned temporal limit for gaps and overlaps
            if gap>0
                temporalDistance = gap;
            else
                temporalDistance = max(numel(q)-1,0);
            end

            if temporalDistance>maxGap
                continue
            end

            if gap>0
                % Non-overlapping fragments: endpoint prediction
                a = Tracks{i,ki(end)};
                b = Tracks{j,kj(1)};

                pa = [a.center_x a.center_y];
                pb = [b.center_x b.center_y];

                va = a.v*[cos(a.yaw_rad) sin(a.yaw_rad)];
                vb = b.v*[cos(b.yaw_rad) sin(b.yaw_rad)];

                d = (norm(pa+gap*dt*va-pb) + ...
                     norm(pb-gap*dt*vb-pa))/2;

                dv = abs(a.speed_mps-b.speed_mps);

                da = abs(atan2(...
                    sin(a.yaw_rad-b.yaw_rad),...
                    cos(a.yaw_rad-b.yaw_rad)));

                consistent = true;

            elseif ~isempty(q)
                % Overlapping fragments: compare common timestamps
                d = zeros(size(q));
                dv = zeros(size(q));
                da = zeros(size(q));

                for n = 1:numel(q)
                    a = Tracks{i,q(n)};
                    b = Tracks{j,q(n)};

                    d(n) = hypot(...
                        a.center_x-b.center_x,...
                        a.center_y-b.center_y);

                    dv(n) = abs(a.speed_mps-b.speed_mps);

                    da(n) = abs(atan2(...
                        sin(a.yaw_rad-b.yaw_rad),...
                        cos(a.yaw_rad-b.yaw_rad)));
                end

                % At least 70% of shared frames must agree
                consistent = mean(...
                    d<=pos_th & ...
                    dv<=speed_th & ...
                    da<=yaw_th) >= 0.7;

                d = median(d);
                dv = median(dv);
                da = median(da);

            else
                continue
            end

            % Overlap duration is only a gate, not a cost penalty
            cost = d/pos_th + ...
                   dv/speed_th + ...
                   da/yaw_th + ...
                   max(gap,0)/max(maxGap,1);

            if consistent && ...
                    d<=pos_th && ...
                    dv<=speed_th && ...
                    da<=yaw_th && ...
                    cost<1 && cost<best

                best = cost;
                pair = [i j];
            end
        end
    end

    if isempty(pair)
        break
    end

    %% Merge the best pair
    i = pair(1);
    j = pair(2);

    ki = find(cellfun(@isstruct,Tracks(i,:)));
    kj = find(cellfun(@isstruct,Tracks(j,:)));

    if numel(ki)>=numel(kj)
        cls = Tracks{i,ki(1)}.object_class;
    else
        cls = Tracks{j,kj(1)}.object_class;
    end

    for q = kj
        if ~isstruct(Tracks{i,q}) || numel(kj)>numel(ki)
            Tracks{i,q} = Tracks{j,q};
        end
    end

    q = find(cellfun(@isstruct,Tracks(i,:)));

    for n = q
        b = Tracks{i,n};
        b.object_class = cls;
        Tracks{i,n} = b;
    end

    Tracks(j,:) = [];
end

%% Refit all dynamic tracks after merging
for i = 1:size(Tracks,1)
    k = find(cellfun(@isstruct,Tracks(i,:)));

    if isempty(k) || Tracks{i,k(1)}.is_static
        continue
    end

    B = [Tracks{i,k}];
    t = k(1):k(end);
    src = interp1(k,1:numel(k),t,'nearest','extrap');

    Z = [[B.center_x]' ...
         [B.center_y]' ...
         [B.length]'   ...
         [B.width]'];

    if numel(k)>2
        Z = filloutliers(...
            Z,'pchip','movmedian',min(w,numel(k)));
    end

    Z = interp1(k,Z,t,'pchip');

    ww = min(...
        2*floor((w-1)/2)+1,...
        2*floor((numel(t)-1)/2)+1);

    if ww>=3
        Z = smoothdata(Z,1,'sgolay',ww);
    end

    %% Correct yaw from the smoothed trajectory
    N = numel(t);
    s = max(1,floor(ww/2));
    n = (1:N)';

    d = Z(min(N,n+s),1:2) - ...
        Z(max(1,n-s),1:2);

    moving = hypot(d(:,1),d(:,2)) > min_move;

    if any(moving)
        yaw = nan(N,1);
        yaw(moving) = unwrap(...
            atan2(d(moving,2),d(moving,1)));

        yaw = fillmissing(...
            yaw,'linear','EndValues','nearest');
    else
        yaw = interp1(...
            k,unwrap(2*[B.yaw_rad]')/2,t,'linear');
    end

    if ww>=3
        yaw = smoothdata(yaw,'sgolay',ww);
    end

    %% Recalculate velocity and angular velocity
    vx = gradient(Z(:,1),dt);
    vy = gradient(Z(:,2),dt);

    v = vx.*cos(yaw) + vy.*sin(yaw);
    omega = gradient(yaw,dt);

    if ww>=3
        v = smoothdata(v,'sgolay',ww);
        omega = smoothdata(omega,'sgolay',ww);
    end

    Z(:,3:4) = max(Z(:,3:4),eps);

    %% Store corrected track
    for n = 1:N
        b = B(src(n));

        b.center_x = Z(n,1);
        b.center_y = Z(n,2);
        b.length = Z(n,3);
        b.width = Z(n,4);

        b.yaw_rad = mod(yaw(n)+pi,2*pi)-pi;
        b.v = v(n);
        b.speed_mps = abs(v(n));
        b.omega = omega(n);
        b.is_static = 0;

        Tracks{i,t(n)} = b;
    end
end
end