function A = selection(P,F,n)
% Two-way tournament; lower fitness wins.
i=randi(size(P,2),n,1); j=randi(size(P,2),n,1);
better=F(j)<F(i); i(better)=j(better);
A=P(:,i);
end
