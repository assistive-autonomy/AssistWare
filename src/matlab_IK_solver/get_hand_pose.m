function lite_vertices = get_hand_pose(params,q)
%GET_HAND_POSE Return 24-by-3 world vertices: hand, left finger, right finger.
%   Q contains seven arm angles and two finger positions, in robot order.
%   Setup is cached on the first call. Run clear get_hand_pose after changing
%   the robot model or collision geometry; changing Q needs no reset.
persistent lite_cache
if isempty(lite_cache)
    lite_cache = initialize_hand(params);
end
lite_vertices = fr3_hand_native(q,lite_cache);
end

function lite_cache = initialize_hand(params)
lite_bodies = params.robot.Bodies;
lite_joint_types = cellfun(@(body)body.Joint.Type,lite_bodies,UniformOutput=false);
lite_q_index = cumsum(~strcmp(lite_joint_types,'fixed'));
lite_link_names = cellstr("fr3_link"+string(1:7));
[lite_found,lite_body] = ismember(lite_link_names,params.robot.BodyNames);
assert(all(lite_found) && numel(params.q)==9 && isequal(lite_q_index(lite_body),1:7));
assert(all(strcmp(lite_joint_types(lite_body),'revolute')));
lite_coeff = zeros(3,4,7,3);
for k = 1:7
    lite_joint = lite_bodies{lite_body(k)}.Joint;
    lite_A = lite_joint.JointToParentTransform; lite_B = lite_joint.ChildToJointTransform;
    lite_a = lite_joint.JointAxis;
    lite_G = zeros(4);
    lite_G(1:3,1:3) = [0 -lite_a(3) lite_a(2);lite_a(3) 0 -lite_a(1);-lite_a(2) lite_a(1) 0];
    lite_F = lite_A*lite_B; lite_coeff(:,:,k,1) = lite_F(1:3,:);
    lite_F = lite_A*lite_G*lite_B; lite_coeff(:,:,k,2) = lite_F(1:3,:);
    lite_F = lite_A*lite_G*lite_G*lite_B; lite_coeff(:,:,k,3) = lite_F(1:3,:);
end
lite_local = zeros(6,24); % xyz and finger slide direction for each vertex.
lite_box_names = params.robot.FrameNames(params.frames);
lite_hand_names = {'fr3_hand','fr3_leftfinger','fr3_rightfinger'};
[~,lite_finger_body] = ismember(lite_hand_names(2:3),params.robot.BodyNames);
assert(all(lite_finger_body>0) && isequal(lite_q_index(lite_finger_body),8:9));
lite_cube = [-1 -1 -1;1 -1 -1;1 1 -1;-1 1 -1;-1 -1 1;1 -1 1;1 1 1;-1 1 1]/2;
for k = 1:3
    lite_v = vertcat(params.boxes{strcmp(lite_box_names,lite_hand_names{k})});
    lite_low = min(lite_v(:,1:3)); lite_high = max(lite_v(:,1:3));
    lite_corners = [lite_cube.*(lite_high-lite_low)+(lite_low+lite_high)/2,ones(8,1)];
    lite_H = getTransform(params.robot,zeros(size(params.q)),lite_hand_names{k},'fr3_link7');
    lite_columns = 8*k-7:8*k;
    lite_local(1:3,lite_columns) = lite_H(1:3,:)*lite_corners.';
    if k>1
        lite_finger = getBody(params.robot,lite_hand_names{k});
        lite_B = lite_finger.Joint.ChildToJointTransform;
        lite_direction = lite_H(1:3,1:3)*lite_B(1:3,1:3).'*lite_finger.Joint.JointAxis(:);
        lite_local(4:6,lite_columns) = repmat(lite_direction,1,8);
    end
end
lite_cache = [lite_coeff(:);lite_local(:)];

% Build the small native calculation once; generated files stay in tempdir.
lite_build = fullfile(tempdir,'matlab_fr3_hand');
if ~isfolder(lite_build), mkdir(lite_build); end
addpath(lite_build);
if exist('fr3_hand_native','file')~=3
    lite_c = [
        "#include ""mex.h"""
        "#include <math.h>"
        "static void point(double *o,const double *r,const double *t,const double *b,double d){"
        " double x=b[0]+d*b[3],y=b[1]+d*b[4],z=b[2]+d*b[5];"
        " for(int m=0;m<3;m++)o[24*m]=t[m]+r[m]*x+r[m+3]*y+r[m+6]*z;"
        "}"
        "void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]){"
        " if(nrhs!=2||nlhs>1||mxGetNumberOfElements(prhs[0])!=9||mxGetNumberOfElements(prhs[1])!=396)"
        "  mexErrMsgIdAndTxt(""fr3:hand:inputs"",""Expected q with 9 entries and the 396-entry cache."");"
        " for(int a=0;a<2;a++)if(!mxIsDouble(prhs[a])||mxIsComplex(prhs[a])||mxIsSparse(prhs[a]))"
        "  mexErrMsgIdAndTxt(""fr3:hand:type"",""Inputs must be full real doubles."");"
        " const double *q=mxGetDoubles(prhs[0]),*c=mxGetDoubles(prhs[1]),*b=c+252;"
        " plhs[0]=mxCreateUninitNumericMatrix(24,3,mxDOUBLE_CLASS,mxREAL);"
        " double *o=mxGetDoubles(plhs[0]);"
        " double r[9]={1,0,0,0,1,0,0,0,1},t[3]={0,0,0};"
        " for(int k=0;k<7;k++){"
        "  double s=sin(q[k]),v=1-cos(q[k]),j[12],rn[9],tn[3];"
        "  for(int e=0;e<12;e++)j[e]=c[k*12+e]+s*c[84+k*12+e]+v*c[168+k*12+e];"
        "  for(int col=0;col<3;col++)for(int row=0;row<3;row++)"
        "   rn[row+3*col]=r[row]*j[3*col]+r[row+3]*j[3*col+1]+r[row+6]*j[3*col+2];"
        "  for(int row=0;row<3;row++)tn[row]=t[row]+r[row]*j[9]+r[row+3]*j[10]+r[row+6]*j[11];"
        "  for(int e=0;e<9;e++)r[e]=rn[e];for(int e=0;e<3;e++)t[e]=tn[e];"
        " }"
        " for(int e=0;e<24;e++)point(o+e,r,t,b+6*e,e<8?0:q[e<16?7:8]);"
        "}"
    ];
    lite_source = fullfile(lite_build,'fr3_hand_native.c');
    lite_file = fopen(lite_source,'w');
    fprintf(lite_file,'%s\n',join(lite_c,newline));
    fclose(lite_file);
    mex('-silent','-R2018a','-outdir',lite_build,lite_source);
end
end
