function tests = test_wait_q
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.oldPath = path;
addpath(fullfile(fileparts(mfilename('fullpath')),'..','manipulation'));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
end

function testStationaryWithNoisyVelocity(testCase)
t = 0:.02:.14;
q = zeros(numel(t),9);
q(:,7) = 1e-4*sin(1:numel(t));
feedback = JointFeedback(t,q,.03*ones(1,9));
actual = wait_q(feedback,zeros(1,7),[]);
verifyLessThanOrEqual(testCase,max(abs(actual)),1e-4);
verifyGreaterThanOrEqual(testCase,t(feedback.Index),.1);
end

function testMovingThroughTarget(testCase)
t = 0:.02:.18;
q = zeros(numel(t),9);
q(:,7) = linspace(-9e-4,9e-4,numel(t));
feedback = JointFeedback(t,q,zeros(1,9));
verifyError(testCase,@()wait_q(feedback,zeros(1,7),[]),'wait_q_test:Exhausted');
end

function testExcursionBetweenMatchingEndpoints(testCase)
t = 0:.02:.12;
q = zeros(numel(t),9); q(3,7) = .0008;
feedback = JointFeedback(t,q,zeros(1,9));
verifyError(testCase,@()wait_q(feedback,zeros(1,7),[]),'wait_q_test:Exhausted');
end

function testStableOutsidePositionTolerance(testCase)
t = 0:.02:.2;
q = zeros(numel(t),9); q(:,1) = .002;
feedback = JointFeedback(t,q,zeros(1,9));
verifyError(testCase,@()wait_q(feedback,zeros(1,7),[]),'wait_q_test:Exhausted');
end

function testFingerToleranceIsPreserved(testCase)
t = 0:.02:.2;
q = zeros(numel(t),9); q(:,8) = .0007;
feedback = JointFeedback(t,q,zeros(1,9));
verifyError(testCase,@()wait_q(feedback,zeros(1,9),[]),'wait_q_test:Exhausted');
end

function testClockResetStartsNewSettlingWindow(testCase)
t = [10 10.04 10.08 2 2.04 2.08 2.12];
feedback = JointFeedback(t,zeros(numel(t),9),.03*ones(1,9));
wait_q(feedback,zeros(1,7),[]);
verifyEqual(testCase,feedback.Index,numel(t));
end
