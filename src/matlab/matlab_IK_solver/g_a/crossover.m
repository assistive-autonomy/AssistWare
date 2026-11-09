function C = crossover(A,B)
% One random blend weight per offspring.
C=A+rand(1,size(A,2)).*(B-A);
end
