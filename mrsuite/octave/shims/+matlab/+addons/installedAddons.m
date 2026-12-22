function T = installedAddons()
% INSTALLEDADDONS  Octave stand-in for MATLAB's matlab.addons.installedAddons.
%
%   T = matlab.addons.installedAddons()
%
% As MATLAB's, a table of Name, Version, Enabled and Identifier, one row a product: under
% Octave, the one installed is Octave itself.
%
% Part of MRSuite's Octave compatibility shims: Osprey's toolbox check, run by every
% module, reads it and keys a containers.Map by its names, which Octave refuses empty. It
% then finds MATLAB's toolboxes missing, inside a try that only warns.

    T = table({'Octave'}, {OCTAVE_VERSION}, true, {'octave'}, ...
              'VariableNames', {'Name', 'Version', 'Enabled', 'Identifier'});
end
