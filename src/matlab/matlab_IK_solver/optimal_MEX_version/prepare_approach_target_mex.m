function [cache,inputs] = prepare_approach_target_mex(params)
% Geometry is cached per robot; scene, fingers, limits and initial q stay live.
persistent robot geometry
if isempty(robot) || robot~=params.robot
    q0 = zeros(size(params.q));
    body = getBody(params.robot,'fr3_link1');
    base = getTransform(params.robot,q0,body.Parent.Name);
    base = base(1:3,:);
    K = zeros(3,4,7,3);
    for k = 1:7
        body = getBody(params.robot,sprintf('fr3_link%d',k)); j = body.Joint;
        A = j.JointToParentTransform; B = j.ChildToJointTransform; a = j.JointAxis;
        G = [0 -a(3) a(2) 0;a(3) 0 -a(1) 0;-a(2) a(1) 0 0;0 0 0 0];
        H = A*B; K(:,:,k,1) = H(1:3,:);
        H = A*G*B; K(:,:,k,2) = H(1:3,:);
        H = A*G*G*B; K(:,:,k,3) = H(1:3,:);
    end
    names = {'fr3_hand','fr3_leftfinger','fr3_rightfinger'};
    frames = params.robot.FrameNames(params.frames);
    C = zeros(3,3); E = zeros(3,3,3); S = zeros(3,2);
    for k = 1:3
        V = vertcat(params.boxes{strcmp(frames,names{k})});
        low = min(V(:,1:3)); high = max(V(:,1:3));
        H = getTransform(params.robot,q0,names{k},'fr3_link7');
        C(:,k) = H(1:3,:)*[(low+high).'/2;1];
        E(:,:,k) = H(1:3,1:3)*diag((high-low)/2);
        if k>1
            body = getBody(params.robot,names{k}); j = body.Joint;
            S(:,k-1) = H(1:3,1:3)*j.ChildToJointTransform(1:3,1:3).'*j.JointAxis(:);
        end
    end
    geometry = [K(:);base(:);C(:);E(:);S(:)];
    robot = params.robot;
end
cache = geometry;
safe_margin = .1;
if isfield(params,'safe_margin'), safe_margin = params.safe_margin; end
inputs = [reshape(params.q(1:7),7,1);params.lb(:);params.ub(:);params.fingers(:);...
    params.target(:);params.down_axis(:);params.down_cos;params.down_penalty;...
    max(params.plate_colbox(:,3))+safe_margin;double(randi(2^32-1))];
if isfield(params,'approach_point'), inputs = [inputs;params.approach_point(:)]; end
end
