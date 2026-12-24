function saveas(h, filename, varargin)
% SAVEAS  Osprey-scoped wrapper of MATLAB's saveas: a figure holding UI containers is
% written by exportapp. Osprey lays out each page of its PDFs (osp_plotModule) in GUI Layout
% Toolbox panels and saves it with saveas, which MATLAB refuses for such a figure since
% R2025a, pointing to exportapp; every other figure is saved by saveas itself.
%
% MRSuite's driver code for Osprey, on the path for its jobs.
    persistent original
    if isempty(original)                         % the saveas this one stands in front of
        here = fileparts(mfilename('fullpath'));
        p = path();
        rmpath(here);
        original = str2func('saveas');
        path(p);
    end
    try
        original(h, filename, varargin{:});
    catch err
        if ~strcmp(err.identifier, 'MATLAB:print:ExportappForPrintFigureWithUIControl')
            rethrow(err);
        end
        exportapp(h, filename);
    end
end
