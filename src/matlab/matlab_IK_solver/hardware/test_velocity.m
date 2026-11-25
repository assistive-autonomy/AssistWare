function test_velocity(twist6,duration,frequency)
% Run with hardware.launch.py control_type:=velocity (add execute:=true to move).
% Twist order: [vx vy vz wx wy wz], in base-frame m/s and rad/s.
% Defaults preserve the previous test: -X at 20 mm/s for five seconds, 30 Hz.
if nargin<1 || isempty(twist6), twist6=[-.02 0 0 0 0 0]; end
if nargin<2 || isempty(duration), duration=5; end
if nargin<3 || isempty(frequency), frequency=30; end
validateattributes(twist6,{'numeric'},{'real','finite','vector','numel',6});
validateattributes(duration,{'numeric'},{'real','finite','scalar','>',0});
validateattributes(frequency,{'numeric'},{'real','finite','scalar','>=',10,'<=',100});
twist6=reshape(double(twist6),1,6);
node = ros2node('/matlab_fr3_velocity_test');
publisher = ros2publisher(node,'/fr3_hardware/twist','geometry_msgs/TwistStamped', ...
    Reliability="reliable",Depth=1);
targets = ros2subscriber(node,'/fr3_hardware/target_pose','geometry_msgs/PoseStamped', ...
    Reliability="reliable",Depth=1,EnableCallback=false);
measured = ros2subscriber(node,'/fr3_hardware/tcp_pose','geometry_msgs/PoseStamped', ...
    Reliability="reliable",Depth=1,EnableCallback=false);
status = ros2subscriber(node,'/fr3_hardware/twist_status','std_msgs/String', ...
    Reliability="reliable",Depth=10,EnableCallback=false);
ready = ros2svcclient(node,'/fr3_hardware/twist_ready','std_srvs/Trigger');
stop = ros2svcclient(node,'/fr3_hardware/twist_stop','std_srvs/Trigger');
for client = {ready,stop}
    if ~waitForServer(client{1},'Timeout',10)
        error('fr3:velocity:BridgeUnavailable', ...
            'MATLAB could not discover %s. Check that hardware bringup is running with control_type:=velocity and that MATLAB uses the same ROS_DOMAIN_ID.', ...
            client{1}.ServiceName);
    end
end
pause(.3); % Discover command and feedback endpoints before starting the clock.
timer=tic;
while true
    response=call(ready,'Timeout',3); % Starts a fresh read-only session after a normal stop.
    if response.success, break; end
    if startsWith(response.message,'Fault:','IgnoreCase',true)
        error('fr3:velocity:BridgeFailed','%s',response.message);
    end
    check_status(status,true); % The previous session's stopped status is expected here.
    if toc(timer)>30, error('fr3:velocity:NotReady','%s',response.message); end
    pause(.1);
end
fprintf('Hardware bridge: %s\n',response.message);

timer = tic;
not_before=stamp_seconds(ros2time(node,'now','system'));
initial = [];
while isempty(initial) && toc(timer)<5
    state=check_status(status,true);
    target=fresh_pose(targets,node,not_before);
    if ~isempty(target) && any(strcmp(state,{'ready','running'})), initial=target; end
    pause(.02);
end
if isempty(initial), error('fr3:velocity:FeedbackMissing','Fresh target pose is unavailable.'); end
initial_tcp = fresh_pose(measured,node,not_before);
last_target = initial;
last_tcp = initial_tcp;
fprintf('Initial target XYZ: [%+.6f %+.6f %+.6f] m\n',initial.xyz);
fprintf('Linear XYZ [%+.4f %+.4f %+.4f] m/s; angular XYZ [%+.4f %+.4f %+.4f] rad/s\n',twist6);
completion = containers.Map({'stop_requested','finished'},{false,false});
cleanup = onCleanup(@() cleanup_velocity(publisher,node,stop,completion));
timer = tic;
count=ceil(duration*frequency);
for sample = 0:count-1
    due = sample/frequency;
    while toc(timer)<due
        check_status(status,false);
        pause(max(0,min(.02,due-toc(timer))));
    end
    if toc(timer)-due>.1
        error('fr3:velocity:Timing','Velocity publication stalled; stopping instead of catching up.');
    end
    check_status(status,false);
    last_target = fresh_pose(targets,node,not_before);
    if isempty(last_target), error('fr3:velocity:FeedbackLost','Target pose feedback is stale.'); end
    tcp = fresh_pose(measured,node,not_before);
    if ~isempty(tcp), last_tcp=tcp; end
    send_twist(publisher,node,twist6);
    fprintf('Twist %d/%d: ',sample+1,count);
    print_delta('target',initial,last_target);
end
while toc(timer)<duration
    check_status(status,false);
    pause(max(0,min(.02,duration-toc(timer))));
end
send_twist(publisher,node,zeros(1,6));
response = call(stop,'Timeout',3);
if ~response.success, error('fr3:velocity:StopRejected','%s',response.message); end
completion('stop_requested')=true;
fprintf('%s\n',response.message);

timer = tic;
while toc(timer)<12
    target = fresh_pose(targets,node,not_before);
    if ~isempty(target), last_target=target; end
    tcp = fresh_pose(measured,node,not_before);
    if ~isempty(tcp), last_tcp=tcp; end
    [state,result]=check_status(status,true);
    if strcmp(state,'stopped')
        % The terminal packet pairs the final target and measured TCP sample.
        if isfield(result,'target') && isfield(result,'measured')
            target=packet_pose(result.target);
            tcp=packet_pose(result.measured);
            if ~isempty(target) && ~isempty(tcp)
                last_target=target;
                last_tcp=tcp;
            end
        end
        completion('finished')=true; %#ok<NASGU> Cleanup observes the shared handle.
        fprintf('Stopped. ');
        print_delta('Final target',initial,last_target);
        if ~isempty(initial_tcp) && ~isempty(last_tcp)
            print_delta('Measured TCP',initial_tcp,last_tcp);
        end
        if isfield(result,'tracking_error') && isnumeric(result.tracking_error) ...
                && numel(result.tracking_error)==2 && all(isfinite(result.tracking_error(:)))
            fprintf('Final tracking error: %.3f mm; %.3f deg\n', ...
                1000*result.tracking_error(1),180/pi*result.tracking_error(2));
        end
        if any(twist6) && norm(last_target.xyz-initial.xyz)<1e-6 ...
                && norm(rotation_delta(initial.quaternion,last_target.quaternion))<1e-6
            error('fr3:velocity:NoTargetChange','No target-position or orientation change was observed.');
        end
        return
    end
    pause(.02);
end
error('fr3:velocity:StopUnconfirmed','Remote stop was not confirmed; inspect the robot.');
end

function send_twist(publisher,node,twist6)
message = ros2message(publisher);
message.header.stamp = ros2time(node,'now','system');
message.header.frame_id = 'base';
message.twist.linear.x = twist6(1);
message.twist.linear.y = twist6(2);
message.twist.linear.z = twist6(3);
message.twist.angular.x = twist6(4);
message.twist.angular.y = twist6(5);
message.twist.angular.z = twist6(6);
send(publisher,message);
end

function pose = fresh_pose(subscriber,node,not_before)
pose = [];
message = subscriber.LatestMessage;
if isempty(message) || ~strcmp(message.header.frame_id,'base'), return; end
now = ros2time(node,'now','system');
stamp=stamp_seconds(message.header.stamp);
age=stamp_seconds(now)-stamp;
p = message.pose.position;
values = [double(p.x) double(p.y) double(p.z)];
q=message.pose.orientation;
quaternion=[double(q.x) double(q.y) double(q.z) double(q.w)];
if stamp>=not_before && age>=-.05 && age<=.5 && all(isfinite([values quaternion])) ...
        && abs(norm(quaternion)-1)<=.001
    pose=struct('xyz',values,'quaternion',quaternion/norm(quaternion));
end
end

function seconds=stamp_seconds(stamp)
seconds=double(stamp.sec)+double(stamp.nanosec)/1e9;
end

function pose=packet_pose(values)
pose=[];
if ~isnumeric(values) || ~isreal(values) || numel(values)~=7 || any(~isfinite(values(:))), return; end
values=reshape(double(values),1,7);
quaternion=values(4:7);
if abs(norm(quaternion)-1)>.001, return; end
pose=struct('xyz',values(1:3),'quaternion',quaternion/norm(quaternion));
end

function vector=rotation_delta(initial,current)
% Shortest base-frame rotation vector; q and -q represent the same orientation.
inverse=[-initial(1:3) initial(4)];
v=current(4)*inverse(1:3)+inverse(4)*current(1:3)+cross(current(1:3),inverse(1:3));
w=current(4)*inverse(4)-dot(current(1:3),inverse(1:3));
if w<0, v=-v; w=-w; end
length=norm(v);
vector=zeros(1,3);
if length>1e-12, vector=v*(2*atan2(length,w)/length); end
end

function print_delta(label,initial,current)
fprintf('%s dXYZ [%+.3f %+.3f %+.3f] mm; dRotation [%+.3f %+.3f %+.3f] mrad\n', ...
    label,1000*(current.xyz-initial.xyz),1000*rotation_delta(initial.quaternion,current.quaternion));
end

function [state,result] = check_status(subscriber,allow_stopped)
state = '';
result = [];
message = subscriber.LatestMessage;
if isempty(message) || isempty(message.data), return; end
result = jsondecode(message.data);
if ~isfield(result,'state'), return; end
state = char(result.state);
% Old/session-closing rejections must not prevent a new readiness handshake.
if strcmp(state,'failed') || (~allow_stopped && any(strcmp(state,{'rejected','stopped'})))
    error('fr3:velocity:BridgeFailed','Velocity bridge %s: %s',state,result.message);
end
end

function cleanup_velocity(publisher,node,stop,completion)
if completion('finished') || completion('stop_requested'), return; end
try
    send_twist(publisher,node,zeros(1,6));
    if isServerAvailable(stop)
        response=call(stop,'Timeout',3);
        fprintf('Cleanup: %s\n',response.message);
    end
catch exception
    warning('fr3:velocity:CleanupFailed','Velocity stop request failed: %s',exception.message);
end
end
