function Tracks = final_class_adjustment(Tracks)
%% Assign one majority class to each track
for i = 1:size(Tracks,1)
    k = find(cellfun(@isstruct,Tracks(i,:)));
    if isempty(k), continue; end

    c = string(cellfun(@(b)b.object_class,Tracks(i,k),...
        'UniformOutput',false));

    [u,~,q] = unique(lower(c),'stable');
    [~,j] = max(accumarray(q(:),1));
    cls = c(find(lower(c)==u(j),1));

    for n = k
        b = Tracks{i,n};
        b.object_class = char(cls);
        Tracks{i,n} = b;
    end
end