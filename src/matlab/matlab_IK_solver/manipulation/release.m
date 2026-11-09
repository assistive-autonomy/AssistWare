function [success,info] = release(params)
% Open the fingers and wait for confirmed full opening.
client = ros2svcclient(params.node,'/fr3/release','std_srvs/Trigger');
waitForServer(client,'Timeout',3);
response = call(client,'Timeout',30);
success = response.success;
info = response.message;
end
