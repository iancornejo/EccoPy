function y = fillmissing(x, method, dim, varargin)
  % Octave 8 lacks fillmissing. This covers the one call ECCO-V makes,
  % fillmissing(x, 'linear', 2, 'EndValues', 'nearest'), from MATLAB's
  % documented behaviour: linear across interior gaps along each row,
  % leading and trailing gaps take the nearest valid value.
  if ~strcmp(method, 'linear') || dim ~= 2
    error('shim covers linear along dim 2 only');
  end
  y = x;
  n = size(x, 2);
  for r = 1:size(x, 1)
    v = find(~isnan(x(r, :)));
    if isempty(v)
      continue
    elseif numel(v) == 1
      y(r, :) = x(r, v);
      continue
    end
    y(r, :) = interp1(v, x(r, v), 1:n, 'linear');
    y(r, 1:v(1) - 1) = x(r, v(1));
    y(r, v(end) + 1:n) = x(r, v(end));
  end
end
