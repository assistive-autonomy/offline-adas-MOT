function Tracks = resolve_final_fragmentaion(Tracks, max_gap_s, pos_th, speed_th, yaw_th, w, yaw_freeze_speed)

dt = 0.1;
maxGap = round(max_gap_s/dt);

% yaw_freeze_speed is expressed in m/s:
%   Group 1: pedestrians
%   Group 2: cars, trucks and other vehicles
%   Group 3: bicycles and motorcycles
validateattributes( ...
    yaw_freeze_speed, ...
    {'numeric'}, ...
    {'real','finite','nonnegative','vector','numel',3});

yaw_freeze_speed = reshape(yaw_freeze_speed,1,3);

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

            if i==j
                continue
            end

            kj = find(cellfun(@isstruct,Tracks(j,:)));

            if isempty(kj) || ...
                    Tracks{j,kj(1)}.is_static || ...
                    ki(1)>=kj(1) || ...
                    kj(end)<=ki(end)

                continue
            end

            gap = kj(1)-ki(end);
            q = intersect(ki,kj);

            % One unsigned temporal limit for gaps and overlaps.
            if gap>0
                temporalDistance = gap;
            else
                temporalDistance = max(numel(q)-1,0);
            end

            if temporalDistance>maxGap
                continue
            end

            if gap>0

                %% Non-overlapping fragments: endpoint prediction
                a = Tracks{i,ki(end)};
                b = Tracks{j,kj(1)};

                pa = [a.center_x a.center_y];
                pb = [b.center_x b.center_y];

                va = a.v*[ ...
                    cos(a.yaw_rad) ...
                    sin(a.yaw_rad)];

                vb = b.v*[ ...
                    cos(b.yaw_rad) ...
                    sin(b.yaw_rad)];

                d = ( ...
                    norm(pa+gap*dt*va-pb) + ...
                    norm(pb-gap*dt*vb-pa)) / 2;

                dv = abs( ...
                    a.speed_mps-b.speed_mps);

                da = abs(atan2( ...
                    sin(a.yaw_rad-b.yaw_rad), ...
                    cos(a.yaw_rad-b.yaw_rad)));

                consistent = true;

            elseif ~isempty(q)

                %% Overlapping fragments: common-frame comparison
                d = zeros(size(q));
                dv = zeros(size(q));
                da = zeros(size(q));

                for n = 1:numel(q)

                    a = Tracks{i,q(n)};
                    b = Tracks{j,q(n)};

                    d(n) = hypot( ...
                        a.center_x-b.center_x, ...
                        a.center_y-b.center_y);

                    dv(n) = abs( ...
                        a.speed_mps-b.speed_mps);

                    da(n) = abs(atan2( ...
                        sin(a.yaw_rad-b.yaw_rad), ...
                        cos(a.yaw_rad-b.yaw_rad)));
                end

                % At least 70% of shared frames must agree.
                consistent = mean( ...
                    (d<=pos_th) & ...
                    (dv<=speed_th) & ...
                    (da<=yaw_th)) >= 0.7;

                d = median(d);
                dv = median(dv);
                da = median(da);

            else
                continue
            end

            % Overlap duration is only a gate, not a cost penalty.
            cost = ...
                d/pos_th + ...
                dv/speed_th + ...
                da/yaw_th + ...
                max(gap,0)/max(maxGap,1);

            if consistent && ...
                    d<=pos_th && ...
                    dv<=speed_th && ...
                    da<=yaw_th && ...
                    cost<1 && ...
                    cost<best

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

        if ~isstruct(Tracks{i,q}) || ...
                numel(kj)>numel(ki)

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

    % Determine the dominant class group.
    g = mode(classgroup({B.object_class}));

    t = k(1):k(end);
    N = numel(t);

    if numel(k)==1

        src = ones(size(t));

    else

        src = interp1( ...
            k, ...
            1:numel(k), ...
            t, ...
            'nearest', ...
            'extrap');
    end

    % Include the detected yaw so it remains available as a fallback.
    Zobserved = [ ...
        [B.center_x]' ...
        [B.center_y]' ...
        [B.length]' ...
        [B.width]' ...
        unwrap(2*[B.yaw_rad]')/2];

    %% Remove isolated measurement outliers
    if numel(k)>2

        outlierWindow = min(w,numel(k));

        Zobserved = filloutliers( ...
            Zobserved, ...
            'pchip', ...
            'movmedian', ...
            outlierWindow);
    end

    % Retain the cleaned measured positions for noise estimation.
    cleanPosition = Zobserved(:,1:2);

    %% Interpolate across missing frames
    if numel(k)==1

        Z = repmat( ...
            Zobserved, ...
            N, ...
            1);

    else

        Z = interp1( ...
            k, ...
            Zobserved, ...
            t, ...
            'pchip');
    end

    %% Smooth the interpolated track
    ww = min( ...
        2*floor((w-1)/2)+1, ...
        2*floor((N-1)/2)+1);

    if ww>=3

        Z = smoothdata( ...
            Z, ...
            1, ...
            'sgolay', ...
            ww);
    end

    %% Estimate the positional noise level
    %
    % This estimates the normal difference between measured positions
    % and the smoothed trajectory. Yaw movement must exceed this noise.
    if numel(k)>1

        fittedPosition = interp1( ...
            t(:), ...
            Z(:,1:2), ...
            k(:), ...
            'linear', ...
            'extrap');

        positionResidual = ...
            cleanPosition-fittedPosition;

        residualMedian = median( ...
            positionResidual, ...
            1, ...
            'omitnan');

        residualMAD = 1.4826*median( ...
            abs(positionResidual-residualMedian), ...
            1, ...
            'omitnan');

        noiseLevel = hypot( ...
            residualMAD(1), ...
            residualMAD(2));

        if ~isfinite(noiseLevel)
            noiseLevel = 0;
        end

    else
        noiseLevel = 0;
    end

    %% Correct yaw using reliable path movement only
    %
    % The direction-estimation interval remains constant at the start
    % and end of the track. The window is shifted instead of shortened.
    %
    % This prevents endpoint yaw rotation caused by short, noisy
    % displacement vectors.
    reliableYawMovement = false(N,1);

    if N>=2

        P = Z(:,1:2);

        if ww>=3

            P = smoothdata( ...
                P, ...
                1, ...
                'sgolay', ...
                ww);
        end

        % Path-direction baseline duration.
        %
        % Vehicles use a longer interval because their orientation should
        % vary smoothly and their detections can contain more position
        % jitter.
        yawDirectionWindowSeconds = [ ...
            0.60, ... % Pedestrian
            1.20, ... % Vehicle
            0.80];    % Bicycle/motorcycle

        yawSpanFrames = max( ...
            2, ...
            round(yawDirectionWindowSeconds(g)/dt));

        yawSpanFrames = min( ...
            yawSpanFrames, ...
            N-1);

        frameIndex = (1:N)';

        % Create a constant-length direction window.
        leftIndex = ...
            frameIndex-floor(yawSpanFrames/2);

        rightIndex = ...
            leftIndex+yawSpanFrames;

        % Shift windows extending before the first frame.
        beforeStart = leftIndex<1;

        leftIndex(beforeStart) = 1;
        rightIndex(beforeStart) = 1+yawSpanFrames;

        % Shift windows extending beyond the last frame.
        afterEnd = rightIndex>N;

        rightIndex(afterEnd) = N;
        leftIndex(afterEnd) = N-yawSpanFrames;

        directionVector = ...
            P(rightIndex,:) - ...
            P(leftIndex,:);

        directionDisplacement = hypot( ...
            directionVector(:,1), ...
            directionVector(:,2));

        directionTime = yawSpanFrames*dt;

        directionSpeed = ...
            directionDisplacement/directionTime;

        % Strong threshold:
        % Start trusting path yaw only when movement exceeds both the
        % physical speed threshold and the estimated noise floor.
        strongDisplacementThreshold = max( ...
            yaw_freeze_speed(g)*directionTime, ...
            4*noiseLevel);

        % Weak threshold:
        % Continue trusting yaw during gradual deceleration.
        weakDisplacementThreshold = max( ...
            0.70*yaw_freeze_speed(g)*directionTime, ...
            3*noiseLevel);

        strongYawMovement = ...
            (directionSpeed > yaw_freeze_speed(g)) & ...
            (directionDisplacement > ...
                strongDisplacementThreshold);

        weakYawMovement = ...
            (directionSpeed > ...
                0.70*yaw_freeze_speed(g)) & ...
            (directionDisplacement > ...
                weakDisplacementThreshold);

        % Require sustained motion before beginning or restarting a
        % path-derived yaw section.
        yawSupportSeconds = [ ...
            0.30, ... % Pedestrian
            0.50, ... % Vehicle
            0.40];    % Bicycle/motorcycle

        minimumYawSupport = max( ...
            2, ...
            round(yawSupportSeconds(g)/dt));

        yawSupport = movsum( ...
            double(strongYawMovement), ...
            [minimumYawSupport-1 minimumYawSupport-1], ...
            'Endpoints', ...
            'shrink');

        confirmedYawMovement = ...
            strongYawMovement & ...
            (yawSupport>=minimumYawSupport);

        %% Apply movement hysteresis
        %
        % Strong movement starts a reliable yaw section.
        % Weak movement keeps the section active while slowing down.
        % Once movement becomes unreliable, yaw is held constant.
        yawMotionActive = false;

        for q = 1:N

            if yawMotionActive

                if weakYawMovement(q)

                    reliableYawMovement(q) = true;

                else

                    yawMotionActive = false;
                end

            else

                if confirmedYawMovement(q)

                    yawMotionActive = true;
                    reliableYawMovement(q) = true;
                end
            end
        end

        %% Construct the corrected yaw
        if any(reliableYawMovement)

            pathYaw = unwrap( ...
                atan2( ...
                    directionVector(:,2), ...
                    directionVector(:,1)));

            % A short median filter removes remaining angular spikes
            % without producing Savitzky-Golay endpoint overshoot.
            yawMedianWindow = min( ...
                5, ...
                2*floor((N-1)/2)+1);

            if yawMedianWindow>=3

                pathYaw = smoothdata( ...
                    pathYaw, ...
                    1, ...
                    'movmedian', ...
                    yawMedianWindow);
            end

            yaw = nan(N,1);

            firstReliable = find( ...
                reliableYawMovement, ...
                1, ...
                'first');

            % Before reliable movement starts, use the first trustworthy
            % path direction.
            yaw(1:firstReliable) = ...
                pathYaw(firstReliable);

            for q = firstReliable+1:N

                if reliableYawMovement(q)

                    % Select the angle equivalent that is closest to the
                    % previous yaw, preventing 2*pi discontinuities.
                    angleDifference = mod( ...
                        pathYaw(q)-yaw(q-1)+pi, ...
                        2*pi)-pi;

                    yaw(q) = ...
                        yaw(q-1)+angleDifference;

                else

                    % Hold the last reliable orientation whenever motion
                    % is too slow or too close to the noise level.
                    yaw(q) = yaw(q-1);
                end
            end

        else

            % No sufficiently reliable path movement exists.
            % Retain the interpolated and smoothed detected orientation.
            yaw = Z(:,5);
        end

    else

        yaw = Z(:,5);
    end

    %% Recalculate velocity and angular velocity
    vx = gradient(Z(:,1),dt);
    vy = gradient(Z(:,2),dt);

    v = ...
        vx.*cos(yaw) + ...
        vy.*sin(yaw);

    omega = gradient(yaw,dt);

    if ww>=3

        v = smoothdata( ...
            v, ...
            1, ...
            'sgolay', ...
            ww);

        omega = smoothdata( ...
            omega, ...
            1, ...
            'sgolay', ...
            ww);
    end

    % Yaw is intentionally held in unreliable movement regions.
    % Therefore, angular velocity must be exactly zero there.
    if any(reliableYawMovement)

        omega(~reliableYawMovement) = 0;
    end

    Z(:,3:4) = max(Z(:,3:4),eps);

    %% Store corrected track
    for n = 1:N

        b = B(src(n));

        b.center_x = Z(n,1);
        b.center_y = Z(n,2);
        b.length   = Z(n,3);
        b.width    = Z(n,4);

        b.yaw_rad = ...
            mod(yaw(n)+pi,2*pi)-pi;

        b.v = v(n);
        b.speed_mps = abs(v(n));
        b.omega = omega(n);
        b.is_static = 0;

        Tracks{i,t(n)} = b;
    end
end
end


function g = classgroup(c)

c = lower(string(c));

% Default group: vehicles.
g = 2*ones(size(c));

% Group 1: pedestrians.
g(contains(c,"ped")) = 1;

% Group 3: bicycles and motorcycles.
g( ...
    contains(c,"bicycle") | ...
    contains(c,"bycycle") | ...
    contains(c,"bike") | ...
    contains(c,"motorcycle") | ...
    contains(c,"motorbike")) = 3;

end