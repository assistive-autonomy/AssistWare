function goal = testing(params,target,hand)
% Home is the first example; any validated seven-joint target is supported.
if nargin<2 || isempty(target), target=[0 -pi/4 0 -3*pi/4 0 pi/2 pi/4]; end
if nargin<3, hand=[]; end
goal = send_q(target,params,hand);
end
