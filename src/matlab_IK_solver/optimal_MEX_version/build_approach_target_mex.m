function build_approach_target_mex
%BUILD_APPROACH_TARGET_MEX Build on this computer; output stays in this folder.
folder = fileparts(mfilename('fullpath'));
clear approach_target_native
if isunix && ~ismac
    mex('-silent','-R2018a','CXXFLAGS=$CXXFLAGS -O3 -march=native -std=c++17 -fno-math-errno -ffp-contract=fast -fopenmp',...
        'LDFLAGS=$LDFLAGS -fopenmp','-outdir',folder,fullfile(folder,'approach_target_native.cpp'));
else
    mex('-silent','-R2018a','-outdir',folder,fullfile(folder,'approach_target_native.cpp'));
end
end
