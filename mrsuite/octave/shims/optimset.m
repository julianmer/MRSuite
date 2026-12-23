function opts = optimset(varargin)
% OPTIMSET  Octave stand-in for MATLAB's optimset, for the optimisers MRSuite shims.
%
%   opts = optimset('Name', val, ...)            the options named, and no others
%   opts = optimset('lsqnonlin')                 defaults for a named solver
%   opts = optimset('lsqnonlin', 'Name', val, ...)   as optimoptions names the solver first
%   opts = optimset(opts, 'Name', val, ...)      override fields
%
% Octave ships an optimset of its own, but it validates option names against its own
% solvers and rejects MATLAB ones such as 'Algorithm'. Osprey calls
% optimset(options,'Display','off','FunValCheck','on','Algorithm','levenberg-marquardt'),
% so this accepts any name rather than policing the list.
%
% As MATLAB's: an option nobody set is left out (MATLAB leaves it empty), so each solver,
% Octave's own fminsearch among them, takes its own default; lsqnonlin and lsqcurvefit
% named give MATLAB's defaults for them (MaxFunEvals and FinDiffRelStep left to the
% solver, which sets them by the number of variables and the difference type); and a
% name is matched regardless of case (Gannet's FitCr sets 'Tolx').

    known = {'Algorithm', 'Display', 'FinDiffRelStep', 'FunValCheck', 'Jacobian', ...
             'LargeScale', 'MaxFunEvals', 'MaxIter', 'OutputFcn', 'TolFun', 'TolX'};
    opts = struct();

    args = varargin;
    % optimset('lsqnonlin') or optimset('lsqnonlin', 'Name', val, ...): the solver's name leads
    % an odd count; optimset('TolX', 1e-6) is pairs
    if mod(numel(args), 2) == 1 && (ischar(args{1}) || isa(args{1}, 'function_handle'))
        solver = args{1};
        if isa(solver, 'function_handle'), solver = func2str(solver); end
        if any(strcmpi(strrep(solver, '@', ''), {'lsqnonlin', 'lsqcurvefit'}))
            opts = struct('Algorithm', 'trust-region-reflective', 'Display', 'final', ...
                          'FunValCheck', 'off', 'Jacobian', 'off', 'MaxIter', 400, ...
                          'TolFun', 1e-6, 'TolX', 1e-6);
        end
        args = args(2:end);
    end
    if ~isempty(args) && isstruct(args{1})
        base = args{1};
        for f = fieldnames(base)'
            opts.(f{1}) = base.(f{1});
        end
        args = args(2:end);
    end
    if mod(numel(args), 2) ~= 0
        error('optimset: options must be name/value pairs.');
    end
    for k = 1:2:numel(args)
        name = args{k};
        names = [known, fieldnames(opts)'];
        match = names(strcmpi(names, name));
        if ~isempty(match), name = match{1}; end
        opts.(name) = args{k + 1};
    end
end
