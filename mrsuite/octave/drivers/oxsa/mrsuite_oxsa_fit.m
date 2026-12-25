function out = mrsuite_oxsa_fit(fid, dwell, frequency, begin_time, exp_offset, prior, known, ...
                                 options)
% MRSUITE_OXSA_FIT  One spectrum through OXSA's AMARES, quietly, as one struct.
%
%   out = mrsuite_oxsa_fit(fid, dwell, frequency, begin_time, exp_offset, prior, known, options)
%
% FID is the complex time-domain signal (a column), DWELL its dwell time in s, FREQUENCY
% the spectrometer frequency in MHz, BEGIN_TIME the time of the first point in s (OXSA's
% beginTime, for its first-order phase), EXP_OFFSET where the prior's peaks are expected,
% in ppm from the carrier (AMARES.amares' expOffset). PRIOR is the name of a set in
% AMARES.priorKnowledge, or a struct of OXSA's three tables (bounds, initialValues,
% priorKnowledge), each a struct array or, as oct2py hands a list over, a cell of structs.
% KNOWN is the cell of set names MRSuite offers (its oxsa.priors(): the folder listed once,
% there; OXSA's own listAllPkFiles globs 'pk*.m', which matches nothing where file names are
% case-sensitive). OPTIONS is a struct of AMARES.amares' and amaresFit's name/value options
% (fixOffset, MaxIter, TolFun, ...).
%
% The fit is OXSA's own AMARES.amares, as its examples and its GUI run it: it finds the
% spectrum's offset from the prior, shifts the prior by it, and takes off the FID's DC
% level before amaresFit fits; the spectrum goes to it as one of OXSA's spec structs.
% OXSA prints the tables of a prior as it assembles them, and amaresFit reports unless told
% to be quiet; both are kept off the session's output here. The peak names come back
% flattened, one per fitted component, as amaresFit's results are laid out.
%
% MRSuite's driver code for OXSA, on the path under every runtime.

    if ischar(prior)
        if ~any(strcmp(prior, known))
            error('OXSA has no prior knowledge ''%s''; it holds: %s', prior, strjoin(known, ', '));
        end
        evalc(sprintf('pk = AMARES.priorKnowledge.%s();', prior));
    else
        pk = prior;
        tables = {'bounds', 'initialValues', 'priorKnowledge'};
        for k = 1:numel(tables)
            if iscell(pk.(tables{k}))
                pk.(tables{k}) = [pk.(tables{k}){:}];
            end
        end
        evalc('AMARES.checkConstraints(pk);');
    end

    n = numel(fid);
    spec.signals = {double(fid(:))};
    spec.samples = n;
    spec.imagingFrequency = frequency;
    spec.dwellTime = dwell;
    spec.timeAxis = (0:n-1).' * dwell;
    spec.ppmAxis = (((0:n-1) - floor(n / 2)) / (n * dwell) / frequency).';

    args = {};
    names = fieldnames(options);
    for k = 1:numel(names)
        args(end+1:end+2) = {names{k}, options.(names{k})};
    end
    fitted = AMARES.amares(spec, 1, 1, begin_time, exp_offset, pk, 0, 'quiet', true, args{:});

    peaks = {};
    for k = 1:numel(pk.initialValues)
        name = pk.initialValues(k).peakName;
        if iscell(name)
            peaks = [peaks, name];
        else
            peaks{end+1} = name;
        end
    end
    out.names = peaks;
    out.results = struct('amplitude', fitted.Amplitudes, 'chemShift', fitted.ChemicalShifts, ...
                         'linewidth', fitted.Linewidths, 'phase', fitted.Phases, ...
                         'sigma', fitted.GaussianSigma);
    out.crb = struct('amplitude', fitted.Standard_deviation_of_Amplitudes, ...
                     'chemShift', fitted.Standard_deviation_of_ChemicalShifts, ...
                     'linewidth', fitted.Standard_deviation_of_Linewidths, ...
                     'phase', fitted.Standard_deviation_of_Phases, ...
                     'sigma', fitted.Standard_deviation_of_GaussianSigma);
    out.offset = fitted.offsetPPM;
    out.reference = AMARES.getActualRefPeakDx(pk);
    out.exitflag = fitted.fitStatus.EXITFLAG;
    out.iterations = fitted.fitStatus.OUTPUT.iterations;
    out.relative_norm = fitted.relativeNorm;
    out.residual_norm = fitted.fitStatus.resNormSq;
end
