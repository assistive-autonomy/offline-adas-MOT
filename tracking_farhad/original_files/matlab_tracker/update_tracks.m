function Tracks = update_tracks(Tracks,D,k,h,th)

D = D(:);
f = intersect({'object_id','route_name'},fieldnames(D));
if ~isempty(f), D = rmfield(D,f); end
if isempty(D), return; end

g = classgroup({D.object_class});
dupTh = 0.5;

for q = 1:3
    di = find(g==q);
    if isempty(di), continue; end

    ti = []; li = [];
    for i = 1:size(Tracks,1)
        j = find(cellfun(@isstruct,Tracks(i,1:k-1)),1,'last');
        if ~isempty(j) && classgroup(Tracks{i,j}.object_class)==q && k-j-1<=h(q)
            ti(end+1) = i;
            li(end+1) = j;
        end
    end

    C = inf(numel(ti),numel(di));
    for i = 1:numel(ti)
        for j = 1:numel(di)
            C(i,j) = trackcost(Tracks{ti(i),li(i)},D(di(j)),q);
        end
    end
    C(C>th(q)) = Inf;

    if isempty(C) || ~any(isfinite(C),'all')
        p = zeros(0,2);
    else
        u = (sum(size(C))+1)*(max(C(isfinite(C)))+1);
        p = matchpairs(C,u);
    end

    for i = 1:size(p,1)
        Tracks{ti(p(i,1)),k} = D(di(p(i,2)));
    end

    for j = setdiff(1:numel(di),p(:,2)')
        b = D(di(j));
        duplicate = false;

        for r = 1:size(p,1)
            duplicate = trackcost(D(di(p(r,2))),b,q) < dupTh;
            if duplicate, break; end
        end

        if ~duplicate
            Tracks(end+1,:) = repmat({NaN},1,size(Tracks,2));
            Tracks{end,k} = b;
        end
    end
end
end

function q = classgroup(c)
c = lower(string(c));
q = 2*ones(size(c));
q(contains(c,"ped")) = 1;
q(contains(c,"bicycle") | contains(c,"bycycle") | contains(c,"bike") | ...
    contains(c,"motorcycle") | contains(c,"motorbike")) = 3;
end

function c = trackcost(a,b,q)
if q==1
    c = norm([a.center_x a.center_y]-[b.center_x b.center_y]);
else
    c = norm(boxcorners(a)-boxcorners(b),'fro');
end
end
