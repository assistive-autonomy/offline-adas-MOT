function Tracks = track_correction(Tracks, w, min_length_track, min_mov_ped_threshold, yaw_freeze_speed)

dt = 0.1;

% yaw_freeze_speed is expressed in m/s:
%   1 = pedestrians
%   2 = cars, trucks and other vehicles
%   3 = bicycles and motorcycles
validateattributes( ...
    yaw_freeze_speed, ...
    {'numeric'}, ...
    {'real','finite','nonnegative','vector','numel',3});

yaw_freeze_speed = reshape(yaw_freeze_speed,1,3);

n = sum(cellfun(@isstruct,Tracks),2);
Tracks = Tracks(n >= min_length_track,:);

for i = 1:size(Tracks,1)

    k = find(cellfun(@isstruct,Tracks(i,:)));
    B = [Tracks{i,k}];

    x = [B.center_x]';
    y = [B.center_y]';

    g = mode(classgroup({B.object_class}));

    t = k(1):k(end);

    %% ---------------------------------------------------------------
    % Noise-aware static/dynamic classification
    %% ---------------------------------------------------------------

    cleanPosition = [x y];
    numberOfObservations = numel(k);

    % Remove isolated position outliers.
    observationWindow = min(w,numberOfObservations);
    observationWindow = 2*floor((observationWindow-1)/2)+1;

    if observationWindow >= 3

        cleanPosition = filloutliers( ...
            cleanPosition, ...
            'linear', ...
            'movmedian', ...
            observationWindow);
    end

    % Interpolate onto every frame to obtain a regularly sampled path.
    motionTime = t(:);

    if numberOfObservations == 1

        motionPosition = repmat( ...
            cleanPosition, ...
            numel(motionTime), ...
            1);

    else

        motionPosition = interp1( ...
            k(:), ...
            cleanPosition, ...
            motionTime, ...
            'linear', ...
            'extrap');
    end

    motionWindow = min( ...
        2*floor((w-1)/2)+1, ...
        2*floor((numel(motionTime)-1)/2)+1);

    if motionWindow >= 3

        motionPosition = smoothdata( ...
            motionPosition, ...
            1, ...
            'sgolay', ...
            motionWindow);
    end

    % Estimate the normal positional jitter around the smooth path.
    if numberOfObservations > 1

        fittedPosition = interp1( ...
            motionTime, ...
            motionPosition, ...
            k(:), ...
            'linear', ...
            'extrap');

        positionResidual = cleanPosition-fittedPosition;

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

    numberOfMotionFrames = size(motionPosition,1);

    if numberOfMotionFrames < 2

        dynamic = false;

    else

        % Use approximately one-second displacement. This suppresses
        % consecutive-frame detection jitter.
        desiredLagFrames = max(1,round(1/dt));

        lagFrames = min( ...
            desiredLagFrames, ...
            numberOfMotionFrames-1);

        lagTime = lagFrames*dt;

        displacementVector = ...
            motionPosition(1+lagFrames:end,:) - ...
            motionPosition(1:end-lagFrames,:);

        lagDisplacement = hypot( ...
            displacementVector(:,1), ...
            displacementVector(:,2));

        lagSpeed = lagDisplacement/lagTime;

        % Minimum meaningful displacement over approximately one second.
        %
        % These values are in metres and are independent of track length.
        minimumLagDisplacement = [ ...
            max(min_mov_ped_threshold,0.20), ...
            0.50, ...
            0.35];

        lagDisplacementThreshold = max( ...
            minimumLagDisplacement(g), ...
            3.5*noiseLevel);

        movingLong = ...
            lagDisplacement > lagDisplacementThreshold;

        movingFraction = mean(movingLong);

        robustLagSpeed = prctile(lagSpeed,75);

        % Coherent movement has a high direction-consistency value.
        % Random noise tends to cancel and gives a low value.
        if any(movingLong)

            movingVectors = displacementVector(movingLong,:);
            movingDistances = lagDisplacement(movingLong);

            directionConsistency = hypot( ...
                sum(movingVectors(:,1)), ...
                sum(movingVectors(:,2))) / ...
                max(sum(movingDistances),eps);

        else
            directionConsistency = 0;
        end

        % Robust start and end positions.
        edgeCount = max( ...
            1, ...
            min( ...
                round(0.15*numberOfMotionFrames), ...
                desiredLagFrames));

        startPosition = median( ...
            motionPosition(1:edgeCount,:), ...
            1, ...
            'omitnan');

        endPosition = median( ...
            motionPosition(end-edgeCount+1:end,:), ...
            1, ...
            'omitnan');

        netDisplacement = hypot( ...
            endPosition(1)-startPosition(1), ...
            endPosition(2)-startPosition(2));

        trackDuration = max( ...
            (motionTime(end)-motionTime(1))*dt, ...
            dt);

        netSpeed = netDisplacement/trackDuration;

        minimumNetDisplacement = [ ...
            max(2*min_mov_ped_threshold,0.45), ...
            1.00, ...
            0.65];

        netDisplacementThreshold = max( ...
            minimumNetDisplacement(g), ...
            4*noiseLevel);

        minimumNetSpeed = [ ...
            0.08, ...
            0.15, ...
            0.10];

        minimumMovingFraction = [ ...
            0.25, ...
            0.15, ...
            0.20];

        minimumRobustSpeed = [ ...
            0.20, ...
            0.50, ...
            0.35];

        minimumDirectionConsistency = [ ...
            0.30, ...
            0.40, ...
            0.35];

        clearNetMotion = ...
            netDisplacement > netDisplacementThreshold && ...
            netSpeed > minimumNetSpeed(g);

        sustainedMotion = ...
            movingFraction >= minimumMovingFraction(g) && ...
            robustLagSpeed >= minimumRobustSpeed(g) && ...
            ( ...
                directionConsistency >= ...
                    minimumDirectionConsistency(g) || ...
                movingFraction >= 0.60 ...
            );

        dynamic = clearNetMotion || sustainedMotion;
    end

    %% ---------------------------------------------------------------
    % Source detection for every interpolated frame
    %% ---------------------------------------------------------------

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

    %% ---------------------------------------------------------------
    % Static-track correction
    %% ---------------------------------------------------------------

    if ~dynamic

        rm = @(z) mean(z(~isoutlier(z,'median')));

        V = [ ...
            x ...
            y ...
            [B.length]' ...
            [B.width]'];

        v = arrayfun( ...
            @(j)rm(V(:,j)), ...
            1:4);

        a = [B.yaw_rad]';

        yaw = 0.5*atan2( ...
            rm(sin(2*a)), ...
            rm(cos(2*a)));

        for j = 1:numel(t)

            b = B(src(j));

            b.center_x = v(1);
            b.center_y = v(2);
            b.length   = v(3);
            b.width    = v(4);
            b.yaw_rad  = yaw;

            b.is_static = 1;
            b.speed_mps = 0;
            b.v = 0;
            b.omega = 0;

            Tracks{i,t(j)} = b;
        end

    else

        %% -----------------------------------------------------------
        % Dynamic-track interpolation and smoothing
        %% -----------------------------------------------------------

        Z = [ ...
            x ...
            y ...
            [B.length]' ...
            [B.width]' ...
            unwrap(2*[B.yaw_rad]')/2];

        if numel(k)>2

            Z = filloutliers( ...
                Z, ...
                'pchip', ...
                'movmedian', ...
                min(w,numel(k)));
        end

        Z = interp1( ...
            k, ...
            Z, ...
            t, ...
            'pchip');

        ww = min( ...
            2*floor((w-1)/2)+1, ...
            2*floor((numel(t)-1)/2)+1);

        if ww>=3

            Z = smoothdata( ...
                Z, ...
                1, ...
                'sgolay', ...
                ww);
        end

        %% -----------------------------------------------------------
        % Noise-aware yaw correction
        %
        % The direction baseline has a constant duration, including near
        % the beginning and end of the track. At the boundaries, the
        % complete window is shifted rather than shortened.
        %
        % Yaw updates are stopped when speed falls below the class-
        % specific yaw_freeze_speed value.
        %% -----------------------------------------------------------

        N = size(Z,1);
        P = Z(:,1:2);

        if ww>=3

            P = smoothdata( ...
                P, ...
                1, ...
                'sgolay', ...
                ww);
        end

        % Duration used to estimate path direction, in seconds.
        %
        % Vehicles use a longer baseline because their orientation should
        % change smoothly and their positions generally have more noise.
        yawDirectionWindowSeconds = [ ...
            0.60, ...
            1.20, ...
            0.80];

        yawSpanFrames = max( ...
            2, ...
            round(yawDirectionWindowSeconds(g)/dt));

        yawSpanFrames = min( ...
            yawSpanFrames, ...
            N-1);

        frameIndex = (1:N)';

        % Construct a constant-length centred window.
        leftIndex = ...
            frameIndex-floor(yawSpanFrames/2);

        rightIndex = ...
            leftIndex+yawSpanFrames;

        % Shift windows that extend before the first frame.
        beforeStart = leftIndex < 1;

        leftIndex(beforeStart) = 1;
        rightIndex(beforeStart) = 1+yawSpanFrames;

        % Shift windows that extend beyond the final frame.
        afterEnd = rightIndex > N;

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

        % A yaw estimate must satisfy both:
        %
        %   1. The class-specific physical speed threshold.
        %   2. A displacement threshold above the estimated noise floor.
        strongDisplacementThreshold = max( ...
            yaw_freeze_speed(g)*directionTime, ...
            4*noiseLevel);

        weakDisplacementThreshold = max( ...
            0.70*yaw_freeze_speed(g)*directionTime, ...
            3*noiseLevel);

        strongYawMovement = ...
            (directionSpeed > yaw_freeze_speed(g)) & ...
            (directionDisplacement > ...
                strongDisplacementThreshold);

        % Hysteresis allows gradual deceleration without rapidly
        % switching movement confidence on and off.
        weakYawMovement = ...
            (directionSpeed > 0.70*yaw_freeze_speed(g)) & ...
            (directionDisplacement > ...
                weakDisplacementThreshold);

        % Require sustained strong movement before path-derived yaw can
        % begin or restart.
        yawSupportSeconds = [ ...
            0.30, ...
            0.50, ...
            0.40];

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
            (yawSupport >= minimumYawSupport);

        % Apply hysteresis.
        reliableYawMovement = false(N,1);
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

        if any(reliableYawMovement)

            % Estimate path yaw using the fixed-length direction vectors.
            pathYaw = unwrap( ...
                atan2( ...
                    directionVector(:,2), ...
                    directionVector(:,1)));

            % The position path is already Savitzky-Golay smoothed and the
            % direction vector spans a relatively long interval. A short
            % median filter removes residual angular spikes without
            % creating endpoint overshoot.
            yawMedianWindow = min( ...
                5, ...
                2*floor((N-1)/2)+1);

            if yawMedianWindow >= 3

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

            % Use the first trustworthy path direction before reliable
            % movement begins.
            yaw(1:firstReliable) = pathYaw(firstReliable);

            for q = firstReliable+1:N

                if reliableYawMovement(q)

                    % Select the equivalent angle nearest the previous yaw.
                    angleDifference = mod( ...
                        pathYaw(q)-yaw(q-1)+pi, ...
                        2*pi)-pi;

                    yaw(q) = ...
                        yaw(q-1)+angleDifference;

                else

                    % Hold the most recent reliable orientation while
                    % movement is too slow or indistinguishable from noise.
                    yaw(q) = yaw(q-1);
                end
            end

        else

            % No section has sufficiently reliable path movement.
            % Preserve the smoothed detected orientation.
            yaw = Z(:,5);
        end

        %% -----------------------------------------------------------
        % Linear and angular velocities
        %% -----------------------------------------------------------

        vx = gradient(Z(:,1),dt);
        vy = gradient(Z(:,2),dt);

        vel = ...
            vx.*cos(yaw) + ...
            vy.*sin(yaw);

        omega = gradient(yaw,dt);

        if ww>=3

            vel = smoothdata( ...
                vel, ...
                1, ...
                'sgolay', ...
                ww);

            omega = smoothdata( ...
                omega, ...
                1, ...
                'sgolay', ...
                ww);
        end

        % The orientation is intentionally held in unreliable movement
        % regions, so angular velocity must be zero there.
        if any(reliableYawMovement)
            omega(~reliableYawMovement) = 0;
        end

        Z(:,3:4) = max(Z(:,3:4),eps);

        for j = 1:numel(t)

            b = B(src(j));

            b.center_x = Z(j,1);
            b.center_y = Z(j,2);
            b.length   = Z(j,3);
            b.width    = Z(j,4);

            b.yaw_rad = ...
                mod(yaw(j)+pi,2*pi)-pi;

            b.is_static = 0;
            b.v = vel(j);
            b.omega = omega(j);
            b.speed_mps = abs(vel(j));

            Tracks{i,t(j)} = b;
        end
    end
end
end


function g = classgroup(c)

c = lower(string(c));

g = 2*ones(size(c));

g(contains(c,"ped")) = 1;

g( ...
    contains(c,"bicycle") | ...
    contains(c,"bycycle") | ...
    contains(c,"bike") | ...
    contains(c,"motorcycle") | ...
    contains(c,"motorbike")) = 3;

end