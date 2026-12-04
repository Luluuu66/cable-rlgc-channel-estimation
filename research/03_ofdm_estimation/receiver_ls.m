function estimate = receiver_ls(Y,X)
% 純接收器：只有已知導頻及收到的頻譜，無法讀取電纜參數或真值。
assert(isequal(size(Y),size(X)) && all(abs(X(:))>0));
estimate = Y./X;
end
