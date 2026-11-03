function hit = collision_check(H,V)
% SAT: groups of eight hand corners versus eight target corners; contact hits.
hit = false; low = min(V)-1e-12; high = max(V)+1e-12;
B = (V([2 4 5],:)-V(1,:))/2; c = (V(1,:)+V(7,:))/2;
for k = 1:8:size(H,1)
    W = H(k:k+7,:);
    if any(max(W)<low | min(W)>high), continue; end
    A = (W([2 4 5],:)-W(1,:))/2; d = (W(1,:)+W(7,:))/2-c;
    X = A([1 1 1 2 2 2 3 3 3],:); Y = B([1 2 3 1 2 3 1 2 3],:);
    L = [A;B;X(:,[2 3 1]).*Y(:,[3 1 2])-X(:,[3 1 2]).*Y(:,[2 3 1])].';
    if ~any(abs(d*L)>sum(abs(A*L))+sum(abs(B*L))+1e-12*sqrt(sum(L.^2)))
        hit = true; return
    end
end
end
