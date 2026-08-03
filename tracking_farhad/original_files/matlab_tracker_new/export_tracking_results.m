function export_tracking_results(frames,Tracks,output_file)

if nargin<3
    output_file = 'tracking_results.json';
end

dt = 0.1;
K = size(Tracks,2);

F = repmat(struct( ...
    'frame_index',0, ...
    'timestamp',[], ...
    'objects',struct([])),K,1);

for k = 1:K
    F(k).frame_index = k;

    if isfield(frames{k},'timestamp')
        F(k).timestamp = frames{k}.timestamp;
    else
        F(k).timestamp = (k-1)*dt;
    end

    ids = find(cellfun(@isstruct,Tracks(:,k)));

    O = repmat(struct( ...
        'track_id','', ...
        'class','', ...
        'is_static',false, ...
        'translation',[], ...
        'size',[], ...
        'yaw_rad',0, ...
        'velocity',[], ...
        'speed_mps',0, ...
        'angular_velocity_radps',0),numel(ids),1);

    for n = 1:numel(ids)
        i = ids(n);
        b = Tracks{i,k};

        v = b.v;
        vx = v*cos(b.yaw_rad);
        vy = v*sin(b.yaw_rad);

        O(n).track_id = sprintf('track_%06d',i);
        O(n).class = b.object_class;
        O(n).is_static = logical(b.is_static);

        O(n).translation = [b.center_x b.center_y];
        O(n).size = [b.length b.width];
        O(n).yaw_rad = b.yaw_rad;

        O(n).velocity = [vx vy];
        O(n).speed_mps = b.speed_mps;
        O(n).angular_velocity_radps = b.omega;
    end

    F(k).objects = O;
end

results = struct;
results.metadata = struct( ...
    'schema_version','1.0', ...
    'format','BEV multi-object tracking', ...
    'coordinate_system','BEV Cartesian', ...
    'sample_period_s',dt, ...
    'number_of_frames',K, ...
    'number_of_tracks',size(Tracks,1));

results.frames = F;

fid = fopen(output_file,'w');
assert(fid~=-1,'Cannot open output file: %s',output_file);
cleanup = onCleanup(@()fclose(fid));

fprintf(fid,'%s',jsonencode(results));
end