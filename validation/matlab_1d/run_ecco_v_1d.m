% ECCO-V's own functions on the series written by validation/compare_1d.py,
% for checking eccopy1d against MATLAB.
%
%   1. python validation/compare_1d.py export input_1d.mat
%   2. in MATLAB, with lrose-ecco's ecco-v/ecco-v_functions on the path:
%        run_ecco_v_1d('input_1d.mat', 'matlab_1d.mat')
%   3. python validation/compare_1d.py compare input_1d.mat matlab_1d.mat
%
% f_classBasic needs a melting-layer field; 20 everywhere (below the
% melting layer nowhere) leaves its rain-below-melting-layer step idle,
% which is what eccopy1d does without one.
function run_ecco_v_1d(infile, outfile)
  s = load(infile);
  dbzText = f_reflTexture(s.dbz, s.pixRad, s.dbzBase);
  convectivity = dbzText ./ s.upperLimDBZ;
  convectivity(convectivity > 1) = 1;
  melt = 20 * ones(size(s.dbz));
  classBasic = f_classBasic(convectivity, s.stratMixed, s.mixedConv, melt, ...
                            s.enlargeMixed, s.enlargeConv);
  save('-v7', outfile, 'dbzText', 'convectivity', 'classBasic');
end
