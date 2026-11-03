function C = mutation(C,lb,ub,s)
% Evolve [1:4,7]; joint 5 is free only at a wrist pole.
n=size(C,2); gene=randi(5,1,n);
pole=C(6,:)==0 | C(6,:)==pi;
gene(pole)=randi(6,1,nnz(pole));
active=[1 2 3 4 7 5]; gene=active(gene);
idx=gene+7*(0:n-1);
lo=reshape(lb(gene),1,[]); hi=reshape(ub(gene),1,[]);
C(idx)=min(max(C(idx)+(2*rand(1,n)-1).*s.*(hi-lo),lo),hi);
end
