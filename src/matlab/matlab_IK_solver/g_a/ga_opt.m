function [best_q,best_f] = ga_opt(params)
% Elitist GA; columns are seven-joint candidates, fingers stay fixed.
q = params.q(1:7);
P = params.lb+(params.ub-params.lb).*rand(7,params.pop_size);
P(:,1) = min(max(reshape(q(1:7),7,1),params.lb),params.ub);
F = fitness(P,params);
for g = 1:params.gen_num
    [~,k] = min(F);
    C = crossover(selection(P,F,params.pop_size-1),selection(P,F,params.pop_size-1));
    C(:,1:floor(params.pop_size/2)) = repmat(P(:,k),1,floor(params.pop_size/2));
    C = min(max(C+(.1*(1-g/params.gen_num)^3+1e-5)*(params.ub-params.lb).*randn(7,params.pop_size-1),params.lb),params.ub);
    P = [P(:,k),C]; 
    F = [F(k);fitness(C,params)];
end
[best_f,k] = min(F); best_q = P(:,k).';
end
