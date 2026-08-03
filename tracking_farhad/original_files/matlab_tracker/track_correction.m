function Tracks = track_correction(Tracks,motion_th,w,min_length_track,min_mov_ped_threshold)

dt = 0.1;
n = sum(cellfun(@isstruct,Tracks),2);
Tracks = Tracks(n>=min_length_track,:);

for i = 1:size(Tracks,1)
    k = find(cellfun(@isstruct,Tracks(i,:)));
    B = [Tracks{i,k}];

    x = [B.center_x]';
    y = [B.center_y]';
    g = mode(classgroup({B.object_class}));
    dynamic = max(range(x),range(y))/numel(k) > motion_th(g);
    t = k(1):k(end);

    if numel(k)==1
        src = ones(size(t));
    else
        src = interp1(k,1:numel(k),t,'nearest','extrap');
    end

    if ~dynamic
        rm = @(z) mean(z(~isoutlier(z,'median')));
        V = [x y [B.length]' [B.width]'];
        v = arrayfun(@(j)rm(V(:,j)),1:4);

        a = [B.yaw_rad]';
        yaw = .5*atan2(rm(sin(2*a)),rm(cos(2*a)));

        for j = 1:numel(t)
            b = B(src(j));
            b.center_x = v(1); b.center_y = v(2);
            b.length   = v(3); b.width    = v(4);
            b.yaw_rad  = yaw;
            b.is_static = 1;
            b.speed_mps = 0;
            b.v = 0;
            b.omega = 0;
            Tracks{i,t(j)} = b;
        end

    else
        Z = [x y [B.length]' [B.width]' unwrap(2*[B.yaw_rad]')/2];

        if numel(k)>2
            Z = filloutliers(Z,'pchip','movmedian',min(w,numel(k)));
        end

        Z = interp1(k,Z,t,'pchip');
        ww = min(2*floor((w-1)/2)+1,...
                 2*floor((numel(t)-1)/2)+1);

        if ww>=3
            Z = smoothdata(Z,1,'sgolay',ww);
        end

        % Correct yaw from the smoothed path direction
        N = size(Z,1);
        s = max(1,floor(ww/2));
        j = (1:N)';
        P = Z(:,1:2);

        if ww>=3
            P = smoothdata(P,1,'sgolay',ww);
        end

        d = P(min(N,j+s),:) - P(max(1,j-s),:);
        moveThreshold = (g==1)*min_mov_ped_threshold + (g~=1)*eps;
        moving = hypot(d(:,1),d(:,2)) > moveThreshold;

        if any(moving)
            yaw = nan(N,1);
            yaw(moving) = unwrap(atan2(d(moving,2),d(moving,1)));
            yaw = fillmissing(yaw,'linear','EndValues','nearest');
            if ww>=3
                yaw = smoothdata(yaw,'sgolay',ww);
            end
        else
            yaw = Z(:,5);
        end

        % Linear and angular velocities
        vx = gradient(Z(:,1),dt);
        vy = gradient(Z(:,2),dt);
        vel = vx.*cos(yaw) + vy.*sin(yaw);
        omega = gradient(yaw,dt);

        if ww>=3
            vel = smoothdata(vel,'sgolay',ww);
            omega = smoothdata(omega,'sgolay',ww);
        end

        Z(:,3:4) = max(Z(:,3:4),eps);

        for j = 1:numel(t)
            b = B(src(j));
            b.center_x = Z(j,1); b.center_y = Z(j,2);
            b.length   = Z(j,3); b.width    = Z(j,4);
            b.yaw_rad  = mod(yaw(j)+pi,2*pi)-pi;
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
g(contains(c,"bicycle") | contains(c,"bycycle") | contains(c,"bike") | ...
  contains(c,"motorcycle") | contains(c,"motorbike")) = 3;
end