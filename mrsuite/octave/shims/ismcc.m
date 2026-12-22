function tf = ismcc()
% ISMCC  Octave stand-in for MATLAB's ismcc: false, as Octave is never MATLAB Compiler.
%
% Part of MRSuite's Octave compatibility shims: Osprey asks `ismcc || isdeployed` in every
% module before its toolbox check, and true would switch it to its compiled app's paths.

    tf = false;
end
