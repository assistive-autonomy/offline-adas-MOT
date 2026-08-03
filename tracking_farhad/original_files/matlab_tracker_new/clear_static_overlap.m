function Tracks = clear_static_overlap(Tracks,n,alpha_position,alpha_ori)

if nargin<2, n=.5; end
if nargin<3, alpha_position=.5; end
if nargin<4, alpha_ori=pi/6; end

%% Merge compatible static tracks from the same master class
while true
    s = static_rows(Tracks);
    best = inf;
    pair = [];

    for p = 1:numel(s)-1
        i = s(p);
        ki = find(cellfun(@isstruct,Tracks(i,:)));
        a = Tracks{i,ki(1)};
        A = polyshape(boxcorners(a));
        aa = area(A);

        for q = p+1:numel(s)
            j = s(q);
            kj = find(cellfun(@isstruct,Tracks(j,:)));
            b = Tracks{j,kj(1)};
            B = polyshape(boxcorners(b));

            ov = area(intersect(A,B))/min(aa,area(B));
            dp = hypot(a.center_x-b.center_x,a.center_y-b.center_y);
            da = oridiff(a.yaw_rad,b.yaw_rad);

            if ov>=n && classgroup(a.object_class)==classgroup(b.object_class) ...
                    && dp<=alpha_position && da<=alpha_ori

                cost = dp/max(alpha_position,eps) + ...
                       da/max(alpha_ori,eps);

                if cost<best
                    best = cost;
                    pair = [i j];
                end
            end
        end
    end

    if isempty(pair), break; end

    Tracks(pair(1),:) = merge_static(Tracks(pair(1),:),Tracks(pair(2),:));
    Tracks(pair(2),:) = [];
end

%% Build the complete static-overlap conflict graph
s = static_rows(Tracks);
m = numel(s);

P = cell(m,1);
A = zeros(m,1);
L = zeros(m,1);
G = zeros(m,1);

for p = 1:m
    k = find(cellfun(@isstruct,Tracks(s(p),:)));
    b = Tracks{s(p),k(1)};

    P{p} = polyshape(boxcorners(b));
    A(p) = area(P{p});
    L(p) = numel(k);
    G(p) = classgroup(b.object_class);
end

E = false(m);
O = zeros(m);

for p = 1:m-1
    for q = p+1:m
        ov = area(intersect(P{p},P{q}))/min(A(p),A(q));

        if ov>=n
            E(p,q) = true;
            E(q,p) = true;
            O(p,q) = ov;
            O(q,p) = ov;
        end
    end
end

%% Resolve conflicts globally
drop = false(m,1);

while any(E(:))
    degree = sum(E,2);
    c = find(degree==max(degree));

    % Pairwise votes preserve the previous removal rules
    if numel(c)>1
        vote = zeros(m,1);
        [u,v] = find(triu(E,1));

        for z = 1:numel(u)
            if G(u(z))==G(v(z))       % Same master class: smaller box loses
                if A(u(z))<=A(v(z))
                    loser = u(z);
                else
                    loser = v(z);
                end
            else                      % Different master classes: shorter loses
                if L(u(z))<=L(v(z))
                    loser = u(z);
                else
                    loser = v(z);
                end
            end

            vote(loser) = vote(loser)+1;
        end

        c = c(vote(c)==max(vote(c)));
    end

    % Prefer removing the track with the greatest total overlap
    if numel(c)>1
        burden = sum(O,2);
        c = c(burden(c)==max(burden(c)));
    end

    % Final deterministic tie-breaks
    if numel(c)>1
        c = c(L(c)==min(L(c)));
    end
    if numel(c)>1
        c = c(A(c)==min(A(c)));
    end

    r = c(1);
    drop(r) = true;

    E(r,:) = false;
    E(:,r) = false;
    O(r,:) = 0;
    O(:,r) = 0;
end

Tracks(s(drop),:) = [];

%% Preserve the previous static–dynamic overlap logic
rm = false(size(Tracks,1),1);

for i = 1:size(Tracks,1)
    ki = find(cellfun(@isstruct,Tracks(i,:)));

    if isempty(ki) || rm(i) || ~Tracks{i,ki(1)}.is_static
        continue
    end

    A = polyshape(boxcorners(Tracks{i,ki(1)}));
    aa = area(A);

    for j = 1:size(Tracks,1)
        if i==j, continue; end

        kj = find(cellfun(@isstruct,Tracks(j,:)));

        if isempty(kj) || Tracks{j,kj(1)}.is_static
            continue
        end

        ov = 0;

        for k = kj
            B = polyshape(boxcorners(Tracks{j,k}));
            ov = ov + area(intersect(A,B))/aa;
        end

        if ov>=n
            rm(i) = true;
            break
        end
    end
end

Tracks(rm,:) = [];
end

function s = static_rows(Tracks)

s = [];

for i = 1:size(Tracks,1)
    k = find(cellfun(@isstruct,Tracks(i,:)),1);

    if ~isempty(k) && Tracks{i,k}.is_static
        s(end+1) = i; %#ok<AGROW>
    end
end
end

function row = merge_static(rowA,rowB)

ka = find(cellfun(@isstruct,rowA));
kb = find(cellfun(@isstruct,rowB));
B = [rowA{ka} rowB{kb}];

if numel(ka)>=numel(kb)
    m = rowA{ka(1)};
else
    m = rowB{kb(1)};
end

m.center_x = mean([B.center_x]);
m.center_y = mean([B.center_y]);
m.length   = mean([B.length]);
m.width    = mean([B.width]);

a = [B.yaw_rad];
m.yaw_rad = .5*atan2(mean(sin(2*a)),mean(cos(2*a)));

c = string({B.object_class});
u = unique(lower(c),'stable');
count = arrayfun(@(x)sum(lower(c)==x),u);
[~,q] = max(count);
m.object_class = char(c(find(lower(c)==u(q),1)));

m.is_static = 1;
m.speed_mps = 0;
m.v = 0;
m.omega = 0;

k = union(ka,kb);
row = repmat({NaN},1,numel(rowA));
row(k) = repmat({m},1,numel(k));
end

function d = oridiff(a,b)

d = .5*abs(atan2(sin(2*(a-b)),cos(2*(a-b))));
end

function g = classgroup(c)

c = lower(string(c));
g = 2;

if contains(c,"ped")
    g = 1;
elseif contains(c,"bicycle") || contains(c,"bycycle") || ...
       contains(c,"bike") || contains(c,"motorcycle") || ...
       contains(c,"motorbike")
    g = 3;
end
end