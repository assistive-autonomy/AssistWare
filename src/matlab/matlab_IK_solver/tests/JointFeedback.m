classdef JointFeedback < handle
    % Recorded feedback for wait_q tests; never connects to ROS.
    properties
        Messages
        Index = 0
    end
    methods
        function obj = JointFeedback(stamps,positions,velocity)
            names = cellstr(["fr3_joint"+string(1:7),"fr3_finger_joint"+string(1:2)]);
            for k = 1:numel(stamps)
                stamp.sec = int32(floor(stamps(k)));
                stamp.nanosec = uint32(round(1e9*(stamps(k)-double(stamp.sec))));
                obj.Messages{k} = struct('name',{names},'position',positions(k,:), ...
                    'velocity',velocity,'header',struct('stamp',stamp));
            end
        end
        function message = receive(obj,~)
            obj.Index = obj.Index+1;
            if obj.Index>numel(obj.Messages)
                error('wait_q_test:Exhausted','Feedback ended before arrival.');
            end
            message = obj.Messages{obj.Index};
        end
    end
end
