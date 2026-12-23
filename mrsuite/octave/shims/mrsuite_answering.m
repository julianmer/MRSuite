function varargout = mrsuite_answering(answers, name, varargin)
% MRSUITE_ANSWERING  A call to a function that asks questions, with the answers given.
%
%   rf = mrsuite_answering({'n'}, 'rf_sinc', 4, 256, 'exc')
%
% Calls NAME with the arguments that follow; each prompt it asks (input) takes the next of
% ANSWERS, text for a prompt for text, a number for one for a number, through MRSuite's
% stand-in for input. A prompt beyond them stops as any other, and none is left for a later
% call.
%
% Part of MRSuite's Octave compatibility shims: FID-A's rf_sinc and rf_gauss ask whether to
% filter or skew the pulse every time, with no argument to say it instead.

    global mrsuite_answers
    mrsuite_answers = answers;
    done = onCleanup(@forget);
    [varargout{1:max(nargout, 1)}] = feval(name, varargin{:});
end


function forget()
    global mrsuite_answers
    mrsuite_answers = {};
end
