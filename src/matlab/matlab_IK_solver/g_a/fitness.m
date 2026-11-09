function [F,c] = fitness(P,params)
persistent robot K C E S base
if isempty(robot) || robot~=params.robot
    [K,C,E,S,base] = geometry(params);
    robot = params.robot;
end
safe_margin = .1;
if isfield(params,'safe_margin'), safe_margin = params.safe_margin; end
T = base;
for k = 1:7
    a = reshape(P(k,:),1,1,[]);
    T = pagemtimes(T,K(:,:,k,1)+sin(a).*K(:,:,k,2)+(1-cos(a)).*K(:,:,k,3));
end
centres = C; centres(:,2:3) = C(:,2:3)+S.*params.fingers;
tip = mean(centres(:,2:3)-squeeze(E(:,3,2:3)),2);
if isfield(params,'approach_point'), tip = params.approach_point(:); end
d = reshape(pagemtimes(T(1:3,:,:),[tip;1]),3,[]).'-params.target;
F = sqrt(sum(d.^2,2));
Rz = reshape(T(3,1:3,:),3,[]).';
z = Rz*(2*E(:,:,1)*params.down_axis);
bad = z>params.down_cos;
F(bad) = params.down_penalty+z(bad)-params.down_cos;
height = Rz*centres+reshape(T(3,4,:),[],1);
for k = 1:3
    height(:,k) = height(:,k)-sum(abs(Rz*E(:,:,k)),2);
end
c = [z-params.down_cos,max(params.plate_colbox(:,3))+safe_margin-min(height,[],2)];
F(c(:,2)>0) = inf;
end

function [K,C,E,S,base] = geometry(p)
q0 = zeros(size(p.q));
body = getBody(p.robot,'fr3_link1');
base = getTransform(p.robot,q0,body.Parent.Name);
K = zeros(4,4,7,3);
for k = 1:7
    body = getBody(p.robot,sprintf('fr3_link%d',k)); j = body.Joint;
    A = j.JointToParentTransform; B = j.ChildToJointTransform; a = j.JointAxis;
    G = [0 -a(3) a(2) 0;a(3) 0 -a(1) 0;-a(2) a(1) 0 0;0 0 0 0];
    K(:,:,k,1) = A*B; K(:,:,k,2) = A*G*B; K(:,:,k,3) = A*G*G*B;
end
names = {'fr3_hand','fr3_leftfinger','fr3_rightfinger'};
frames = p.robot.FrameNames(p.frames);
C = zeros(3,3); E = zeros(3,3,3); S = zeros(3,2);
for k = 1:3
    V = vertcat(p.boxes{strcmp(frames,names{k})});
    low = min(V(:,1:3)); high = max(V(:,1:3));
    H = getTransform(p.robot,q0,names{k},'fr3_link7');
    C(:,k) = H(1:3,:)*[(low+high).'/2;1];
    E(:,:,k) = H(1:3,1:3)*diag((high-low)/2);
    if k>1
        body = getBody(p.robot,names{k}); j = body.Joint;
        S(:,k-1) = H(1:3,1:3)*j.ChildToJointTransform(1:3,1:3).'*j.JointAxis(:);
    end
end
end
