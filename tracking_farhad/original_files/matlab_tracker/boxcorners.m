function P = boxcorners(b)
R = [cos(b.yaw_rad) -sin(b.yaw_rad); sin(b.yaw_rad) cos(b.yaw_rad)];
P = [-b.length/2  b.width/2;
    b.length/2  b.width/2;
    b.length/2 -b.width/2;
    -b.length/2 -b.width/2] * R' + [b.center_x b.center_y];
[~,i] = min(P(:,1)-P(:,2));
P = circshift(P,1-i);
end